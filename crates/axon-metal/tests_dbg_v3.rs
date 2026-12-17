#[test]
fn dbg_v3_select() {
    use axon_metal::ir::*;
    let mut body: Vec<MetalNode> = vec![];
    body.push(MetalNode::new("a".into(), MetalOp::IntConst { value: 1 }).with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Sgpr));
    body.push(MetalNode::new("b".into(), MetalOp::IntConst { value: 0 }).with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Sgpr));
    body.push(MetalNode::new("sel".into(), MetalOp::Select { cond: "a".into(), then_val: "a".into(), else_val: "b".into() })
        .with_ty(MetalType::Scalar(ScalarType::I64), RegClass::Vgpr));
    let k = MetalKernel {
        name: "dbg".into(), target: TargetArch::Gfx1151, wave_size: 32, body,
        ..Default::default()
    };
    let m = MetalModule { name: "dbg".into(), kernels: vec![k], ..Default::default() };
    let rep = axon_metal::verify::verify_module(&m, None, false);
    println!("passed={} diags={:?}", rep.passed, rep.diagnostics);
    assert!(rep.passed);
}
