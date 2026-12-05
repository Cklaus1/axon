//! Tier-2 Semantic Lowering Bridge: `axon-meta-exec` `SemanticModule` JSON -> `axon-polyglot` `PolyModule`.
//!
//! Lowers compile-time generated `TypeDef` structs (`Unit`, `Bool`, `I64`, `F64`, `Str`, `Bytes`,
//! `Struct`, `List<T>`) and SSA `FunctionIr` bodies (`Const`, `Add`, `Sub`, `Mul`, `Div`, `Eq`,
//! `Lt`, `Gt`, `And`, `Or`, `Not`, `Select`, `Call`, `Return`) directly into LLVM-compilable
//! `PolyModule` functions so compile-time metaprograms execute at native `-O3 -flto=full` speed
//! alongside Python, TypeScript, C, and Rust with zero FFI glue.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::error::{PolyglotError, Result};
use crate::ir::{
    BinOp, Expr, Param, PolyFunction, PolyModule, PolyType, SourceLang, Stmt, StructDef,
    StructField, UnaryOp,
};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum MetaIrType {
    Unit,
    Bool,
    I64,
    F64,
    Str,
    Bytes,
    Struct(String),
    List(Box<MetaIrType>),
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
enum MetaIrValue {
    Unit,
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<MetaIrValue>),
}

#[derive(Debug, Clone, Deserialize)]
struct MetaFieldDef {
    name: String,
    ty: MetaIrType,
}

#[derive(Debug, Clone, Deserialize)]
struct MetaTypeDef {
    name: String,
    #[serde(default)]
    fields: Vec<MetaFieldDef>,
}

#[derive(Debug, Clone, Deserialize)]
struct MetaParamDef {
    name: String,
    ty: MetaIrType,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum MetaIrOp {
    Const {
        dst: String,
        ty: MetaIrType,
        value: MetaIrValue,
    },
    Add {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Sub {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Mul {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Div {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Eq {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Lt {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Gt {
        dst: String,
        lhs: String,
        rhs: String,
    },
    And {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Or {
        dst: String,
        lhs: String,
        rhs: String,
    },
    Not {
        dst: String,
        operand: String,
    },
    Select {
        dst: String,
        cond: String,
        then_val: String,
        else_val: String,
    },
    Call {
        dst: String,
        callee: String,
        args: Vec<String>,
    },
    Return {
        value: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct MetaFunctionIr {
    name: String,
    #[serde(default)]
    params: Vec<MetaParamDef>,
    return_type: MetaIrType,
    #[serde(default)]
    ops: Vec<MetaIrOp>,
}

#[derive(Debug, Clone, Deserialize)]
struct MetaSemanticModuleWire {
    name: String,
    #[serde(default)]
    types: BTreeMap<String, MetaTypeDef>,
    #[serde(default)]
    functions: BTreeMap<String, MetaFunctionIr>,
}

fn lower_meta_type(ty: &MetaIrType, module: &PolyModule) -> Result<PolyType> {
    match ty {
        MetaIrType::Unit => Ok(PolyType::Void),
        MetaIrType::Bool => Ok(PolyType::Bool),
        MetaIrType::I64 => Ok(PolyType::I64),
        MetaIrType::F64 => Ok(PolyType::F64),
        MetaIrType::Str => Ok(PolyType::StrSlice),
        MetaIrType::Bytes => Ok(PolyType::SliceU8),
        MetaIrType::Struct(name) => module
            .find_struct_id(name)
            .map(PolyType::PtrStruct)
            .ok_or_else(|| PolyglotError::TypeError {
                function: "<meta_bridge>".into(),
                msg: format!("unknown SemanticModule struct '{name}'"),
            }),
        MetaIrType::List(inner) => match inner.as_ref() {
            MetaIrType::I64 => Ok(PolyType::SliceI64),
            MetaIrType::F64 => Ok(PolyType::SliceF64),
            MetaIrType::Bytes => Ok(PolyType::SliceU8),
            other => Err(PolyglotError::TypeError {
                function: "<meta_bridge>".into(),
                msg: format!("unsupported SemanticModule list element type {other:?}"),
            }),
        },
    }
}

/// Lower an `axon-meta-exec` `SemanticModule` serialized as JSON into a native-compilable `PolyModule`.
pub fn lower_semantic_module_json(semantic_json: &str) -> Result<PolyModule> {
    let wire: MetaSemanticModuleWire = serde_json::from_str(semantic_json)?;
    let mut module = PolyModule::new(wire.name);

    // Pass 1: register struct placeholders so mutually/forward-referenced structs resolve deterministically.
    for tdef in wire.types.values() {
        module.add_struct(StructDef {
            name: tdef.name.clone(),
            fields: Vec::new(),
        });
    }
    // Pass 2: populate concrete field layouts.
    for tdef in wire.types.values() {
        let mut fields = Vec::with_capacity(tdef.fields.len());
        for f in &tdef.fields {
            let fty = lower_meta_type(&f.ty, &module)?;
            fields.push(StructField {
                name: f.name.clone(),
                ty: fty,
            });
        }
        module.add_struct(StructDef {
            name: tdef.name.clone(),
            fields,
        });
    }

    // Pass 3: lower every SSA `FunctionIr` into a `PolyFunction`.
    for f in wire.functions.values() {
        let mut params = Vec::with_capacity(f.params.len());
        for p in &f.params {
            let pty = lower_meta_type(&p.ty, &module)?;
            params.push(Param {
                name: p.name.clone(),
                ty: pty,
                noalias: pty.is_ptr(),
            });
        }
        let ret_type = lower_meta_type(&f.return_type, &module)?;
        let mut body = Vec::with_capacity(f.ops.len());

        for op in &f.ops {
            match op {
                MetaIrOp::Const { dst, ty, value } => {
                    let pty = lower_meta_type(ty, &module)?;
                    let init = match value {
                        MetaIrValue::I64(v) => Expr::int(*v),
                        MetaIrValue::F64(v) => Expr::float(*v),
                        MetaIrValue::Bool(v) => Expr::bool(*v),
                        MetaIrValue::Unit => Expr::int(0),
                        MetaIrValue::Str(_) | MetaIrValue::Bytes(_) | MetaIrValue::List(_) => {
                            return Err(PolyglotError::CodegenError(format!(
                                "non-scalar const value in SemanticModule function '{}'",
                                f.name
                            )));
                        }
                    };
                    body.push(Stmt::VarDecl {
                        name: dst.clone(),
                        ty: Some(pty),
                        init,
                    });
                }
                MetaIrOp::Add { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::bin(BinOp::Add, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Sub { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::bin(BinOp::Sub, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Mul { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::bin(BinOp::Mul, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Div { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::bin(BinOp::Div, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Eq { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::bin(BinOp::Eq, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Lt { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::bin(BinOp::Lt, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Gt { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::bin(BinOp::Gt, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::And { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::bin(BinOp::And, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Or { dst, lhs, rhs } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::bin(BinOp::Or, Expr::var(lhs), Expr::var(rhs)),
                }),
                MetaIrOp::Not { dst, operand } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: Some(PolyType::Bool),
                    init: Expr::unary(UnaryOp::Not, Expr::var(operand)),
                }),
                MetaIrOp::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::Select {
                        cond: Box::new(Expr::var(cond)),
                        then_expr: Box::new(Expr::var(then_val)),
                        else_expr: Box::new(Expr::var(else_val)),
                    },
                }),
                MetaIrOp::Call { dst, callee, args } => body.push(Stmt::VarDecl {
                    name: dst.clone(),
                    ty: None,
                    init: Expr::Call {
                        callee: callee.clone(),
                        args: args.iter().map(Expr::var).collect(),
                    },
                }),
                MetaIrOp::Return { value } => body.push(Stmt::Return {
                    value: value.as_ref().map(Expr::var),
                }),
            }
        }

        module.functions.push(PolyFunction {
            name: f.name.clone(),
            source_lang: SourceLang::PolyIr,
            params,
            ret_type,
            noalias: true,
            pure: false,
            fast_math: false,
            gpu_kernel: false,
            body,
        });
    }

    Ok(module)
}
