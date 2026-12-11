use crate::core_vm::VirtualMachine;
use crate::foreign_functions::{ForeignFunctionCallbackResult, ForeignFunctionContext};
use crate::VirtualMachineResult;
use stoffel_vm_types::core_types::{Value, F64};

pub(super) fn register(vm: &mut VirtualMachine) -> VirtualMachineResult<()> {
    register_unary(vm, "Math.sign", |x| if x < 0.0 { -1.0 } else { 1.0 })?;
    register_unary(vm, "Math.abs", f64::abs)?;
    register_unary(vm, "Math.exp", libm::exp)?;
    register_unary(vm, "Math.log", libm::log)?;
    register_unary(vm, "Math.reciprocal", f64::recip)?;
    register_unary(vm, "Math.inv_sqrt", |x| libm::sqrt(x).recip())?;
    register_unary(vm, "Math.sqrt", libm::sqrt)?;
    register_unary(vm, "Math.sin", libm::sin)?;
    register_unary(vm, "Math.cos", libm::cos)?;
    register_unary(vm, "Math.tan", libm::tan)?;
    register_unary(vm, "Math.tanh", libm::tanh)?;
    register_unary(vm, "Math.sigmoid", sigmoid)?;
    register_unary(vm, "Math.gelu", gelu)?;
    register_unary(vm, "Math.silu", |x| x * sigmoid(x))?;
    vm.try_register_typed_foreign_function("Math.cossin", cossin)?;
    vm.try_register_typed_foreign_function("Math.polynomial", polynomial)
}

fn clear_fixed(value: &Value, name: &str) -> ForeignFunctionCallbackResult<f64> {
    match value {
        Value::Float(F64(x)) if x.is_finite() => Ok(*x),
        _ => Err(format!("{name} must be a finite clear fix64").into()),
    }
}

fn finite_result(name: &str, value: f64) -> ForeignFunctionCallbackResult<Value> {
    if value.is_finite() {
        Ok(Value::Float(F64(value)))
    } else {
        Err(format!("{name} has no finite real result for these arguments").into())
    }
}

fn unary_argument(
    ctx: &ForeignFunctionContext<'_>,
    name: &'static str,
) -> ForeignFunctionCallbackResult<f64> {
    let args = ctx.named_args(name);
    args.require_exact(1, "1 argument: x")?;
    clear_fixed(args.get(0)?, "x")
}

fn register_unary(
    vm: &mut VirtualMachine,
    name: &'static str,
    operation: fn(f64) -> f64,
) -> VirtualMachineResult<()> {
    vm.try_register_typed_foreign_function(name, move |ctx| {
        finite_result(name, operation(unary_argument(&ctx, name)?))
    })
}

fn sigmoid(x: f64) -> f64 {
    // Both branches exponentiate a non-positive value, including in the tails.
    let z = libm::exp(-x.abs());
    if x < 0.0 {
        z / (1.0 + z)
    } else {
        1.0 / (1.0 + z)
    }
}

fn gelu(x: f64) -> f64 {
    // nada-numpy's default tanh approximation, using (1 + tanh(t))/2 =
    // sigmoid(2t) to avoid cancellation for negative inputs.
    let t = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x);
    x * sigmoid(2.0 * t)
}

fn cossin(mut ctx: ForeignFunctionContext<'_>) -> ForeignFunctionCallbackResult<Value> {
    let x = unary_argument(&ctx, "Math.cossin")?;
    let (sin, cos) = libm::sincos(x);
    let pair = ctx.create_array_ref(2)?;
    ctx.push_array_ref_values(pair, &[Value::Float(F64(cos)), Value::Float(F64(sin))])?;
    Ok(pair.into())
}

fn polynomial(mut ctx: ForeignFunctionContext<'_>) -> ForeignFunctionCallbackResult<Value> {
    let args = ctx.named_args("Math.polynomial");
    args.require_exact(2, "2 arguments: x and coefficients")?;
    let x = clear_fixed(args.get(0)?, "x")?;
    let coefficients = args.array_ref(1, "coefficients")?;
    let values = super::collect_array_values(&mut ctx, coefficients)?;
    if values.is_empty() {
        return Err("Math.polynomial requires at least one coefficient".into());
    }
    // The first coefficient is the linear term. Horner's rule hence ends
    // with a multiplication by x.
    let mut result = 0.0;
    for value in values.iter().rev() {
        result = (result + clear_fixed(value, "coefficient")?) * x;
    }
    finite_result("Math.polynomial", result)
}
