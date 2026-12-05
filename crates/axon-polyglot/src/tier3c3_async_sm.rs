//! Tier 3C-3 — Bounded Stackless `async` / `Future` Poll State-Machine Compiler.
//!
//! Compiles cooperative `async fn` pipelines with arbitrary `.await` suspension points into:
//!   1. A POD `#[repr(C)]` `FutureState` struct (`{ state: i32, locals... }`),
//!   2. `<task>_init(st: *mut FutureState, params...)`,
//!   3. `<task>_poll(st: *mut FutureState, poll_cb: FnPtr) -> OptionI64`
//!      where `None` = `Poll::Pending` and `Some(val)` = `Poll::Ready(val)`!
//!
//! Dispatched via O(1) LLVM `switch i32 %state` (`Stmt::MatchEnum`) — zero heap coroutine frames,
//! zero `tokio` runtime overhead, zero GC, and 100% SysV x86-64 ABI compatible.

use crate::ir::{
    BinOp, Expr, MatchArm, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, StructDef,
    StructField,
};

/// A single sequential step in a bounded stackless `async` task.
#[derive(Debug, Clone)]
pub enum AsyncStep {
    /// Synchronous compute step updating a field on the `FutureState` struct (`st.<field> = expr`).
    AssignField { field: String, value: Expr },
    /// Suspension point (`.await`): calls `poll_cb(tag_id, arg_expr) -> OptionI64` (`None` = Pending,
    /// `Some(v)` = Ready(v)). On `Pending`, preserves current state and returns `None`; on `Ready`,
    /// stores `v` into `st.<dst_field>` and transitions immediately to the next state!
    AwaitPoll {
        poll_tag: i64,
        arg: Expr,
        dst_field: String,
    },
    /// Terminal completion step: marks `state = DONE` and returns `Some(value)` (`Poll::Ready`).
    Ready { value: Expr },
}

/// Complete specification of a Tier-3C-3 stackless async task.
#[derive(Debug, Clone)]
pub struct AsyncTaskSpec {
    pub task_name: String,
    /// Persistent local fields stored in the POD `FutureState` struct (surviving across `.await`).
    pub state_fields: Vec<(String, PolyType)>,
    /// Initial parameters copied into matching state fields by `<task>_init`.
    pub init_params: Vec<(String, PolyType)>,
    pub steps: Vec<AsyncStep>,
}

/// Lower an `AsyncTaskSpec` into a POD `FutureState` struct, `<task>_init`, and `<task>_poll`
/// inside `module`. Returns `(struct_id, init_fn_name, poll_fn_name)`.
pub fn lower_async_task_to_poll_sm(
    module: &mut PolyModule,
    spec: &AsyncTaskSpec,
) -> (u32, String, String) {
    let mut fields = vec![StructField {
        name: "state".into(),
        ty: PolyType::I32,
    }];
    for (fname, fty) in &spec.state_fields {
        fields.push(StructField {
            name: fname.clone(),
            ty: *fty,
        });
    }
    let struct_id = module.add_struct(StructDef {
        name: format!("{}Future", spec.task_name),
        fields,
    });

    let init_name = format!("{}_init", spec.task_name);
    let poll_name = format!("{}_poll", spec.task_name);

    // 1. `<task>_init(st, params...)`
    let mut init_params = vec![Param {
        name: "st".into(),
        ty: PolyType::PtrStruct(struct_id),
        noalias: true,
    }];
    let mut init_body = vec![Stmt::FieldAssign {
        target: "st".into(),
        field: "state".into(),
        value: Expr::Cast {
            expr: Box::new(Expr::int(0)),
            target: PolyType::I32,
        },
    }];
    for (pname, pty) in &spec.init_params {
        init_params.push(Param::new(pname, *pty));
        init_body.push(Stmt::FieldAssign {
            target: "st".into(),
            field: pname.clone(),
            value: Expr::var(pname),
        });
    }
    init_body.push(Stmt::Return { value: None });

    module.functions.push(PolyFunction {
        name: init_name.clone(),
        source_lang: SourceLang::PolyIr,
        params: init_params,
        ret_type: PolyType::Void,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: init_body,
    });

    // 2. `<task>_poll(st, poll_cb) -> OptionI64` (None = Pending, Some(v) = Ready(v))
    //    Loops internally so ready states fall through without wasting a poll round-trip!
    let done_state = spec.steps.len() as i32;
    let mut arms = Vec::with_capacity(spec.steps.len() + 1);

    for (idx, step) in spec.steps.iter().enumerate() {
        let cur_tag = idx as i32;
        let next_tag = (idx + 1) as i32;
        let body = match step {
            AsyncStep::AssignField { field, value } => vec![
                Stmt::FieldAssign {
                    target: "st".into(),
                    field: field.clone(),
                    value: value.clone(),
                },
                Stmt::FieldAssign {
                    target: "st".into(),
                    field: "state".into(),
                    value: Expr::Cast {
                        expr: Box::new(Expr::int(next_tag as i64)),
                        target: PolyType::I32,
                    },
                },
            ],
            AsyncStep::AwaitPoll {
                poll_tag,
                arg,
                dst_field,
            } => vec![
                Stmt::VarDecl {
                    name: "__poll_res".into(),
                    ty: Some(PolyType::OptionI64),
                    init: Expr::HostCallback {
                        fn_ptr: Box::new(Expr::var("poll_cb")),
                        args: vec![Expr::int(*poll_tag), arg.clone()],
                        ret_ty: PolyType::OptionI64,
                    },
                },
                Stmt::If {
                    cond: Expr::IsSome {
                        expr: Box::new(Expr::var("__poll_res")),
                    },
                    then_body: vec![
                        Stmt::FieldAssign {
                            target: "st".into(),
                            field: dst_field.clone(),
                            value: Expr::UnwrapOr {
                                expr: Box::new(Expr::var("__poll_res")),
                                default: Box::new(Expr::int(0)),
                            },
                        },
                        Stmt::FieldAssign {
                            target: "st".into(),
                            field: "state".into(),
                            value: Expr::Cast {
                                expr: Box::new(Expr::int(next_tag as i64)),
                                target: PolyType::I32,
                            },
                        },
                    ],
                    else_body: vec![Stmt::Return {
                        value: Some(Expr::OptionNone {
                            opt_ty: PolyType::OptionI64,
                        }),
                    }],
                },
            ],
            AsyncStep::Ready { value } => vec![
                Stmt::FieldAssign {
                    target: "st".into(),
                    field: "state".into(),
                    value: Expr::Cast {
                        expr: Box::new(Expr::int(done_state as i64)),
                        target: PolyType::I32,
                    },
                },
                Stmt::Return {
                    value: Some(Expr::OptionSome {
                        value: Box::new(value.clone()),
                        opt_ty: PolyType::OptionI64,
                    }),
                },
            ],
        };
        arms.push(MatchArm {
            tag: cur_tag,
            binding: None,
            body,
        });
    }

    arms.push(MatchArm {
        tag: done_state,
        binding: None,
        body: vec![Stmt::Return {
            value: Some(Expr::OptionNone {
                opt_ty: PolyType::OptionI64,
            }),
        }],
    });

    module.functions.push(PolyFunction {
        name: poll_name.clone(),
        source_lang: SourceLang::PolyIr,
        params: vec![
            Param {
                name: "st".into(),
                ty: PolyType::PtrStruct(struct_id),
                noalias: true,
            },
            Param {
                name: "poll_cb".into(),
                ty: PolyType::FnPtr,
                noalias: false,
            },
        ],
        ret_type: PolyType::OptionI64,
        noalias: true,
        pure: false,
        fast_math: false,
        gpu_kernel: false,
        body: vec![
            Stmt::While {
                cond: Expr::bin(
                    BinOp::Lt,
                    Expr::Field {
                        base: Box::new(Expr::var("st")),
                        field: "state".into(),
                    },
                    Expr::Cast {
                        expr: Box::new(Expr::int(done_state as i64)),
                        target: PolyType::I32,
                    },
                ),
                body: vec![Stmt::MatchEnum {
                    scrutinee: Expr::Field {
                        base: Box::new(Expr::var("st")),
                        field: "state".into(),
                    },
                    arms,
                    default_body: vec![Stmt::Return {
                        value: Some(Expr::OptionNone {
                            opt_ty: PolyType::OptionI64,
                        }),
                    }],
                }],
            },
            Stmt::Return {
                value: Some(Expr::OptionNone {
                    opt_ty: PolyType::OptionI64,
                }),
            },
        ],
    });

    (struct_id, init_name, poll_name)
}
