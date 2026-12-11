# Private nonlinear math

Client 0 supplies a decimal input in `[-8, 8]`. Five HoneyBadger parties compute its exponential, then send the result back to client 0. For the example input of 0.5, the client receives approximately 1.649. The program returns the public status value 0.

```sh
stoffel run crates/stoffel-lang/examples/mpc_nonlinear_math --local \
  --client-input 0=0.5 --expected-output-clients 1
```

Other projects can import the same compiler-supplied module.

```python
import std.secret_math as m

def main() -> int64:
  var x: secret fix64 = ClientStore.take_share_fixed(0, 0)
  var y: secret fix64 = m.polynomial(x, [2.0, 3.0])
  MpcOutput.send_to_client(0, y)
  return 0
```

Here the polynomial is `2*x + 3*x*x`. Coefficients and list lengths are public. To evaluate several private inputs, apply the scalar function to each element. The import needs a one-shot HoneyBadger session with the default 64-bit fixed-point type and 16 fractional bits.

| Functions | Supported inputs and conventions |
| --- | --- |
| `sign`, `abs` | `sign(0)` returns +1. The absolute value must fit in the result type. |
| `polynomial` | At least one public coefficient, starting with the linear term. All intermediate results must fit. |
| `exp` | Inputs from −8 to 8. |
| `log`, `inv_sqrt`, `sqrt` | Inputs from 1/16 to 256. `sqrt` also accepts zero. The logarithm uses base e. |
| `reciprocal` | A nonzero input with a representable reciprocal. |
| `cossin`, `sin`, `cos`, `tan` | Radians from −2π to 2π. `cossin` returns cosine first. For tangent, the absolute cosine must be at least 0.25. |
| `sigmoid`, `tanh`, `gelu`, `silu` | Sigmoid saturates below −8 and above 8. Tanh supports [−8, 8]. GELU and SiLU support [−16, 16]. GELU uses the tanh approximation. |

The functions use a fixed sequence of operations for each public input shape. The caller must supply inputs in the documented domains. The parties keep the values shared through comparison, division and range reduction. Probabilistic truncation during multiplication can change the low bits between runs.

The function conventions come from [nada-numpy PR #53](https://github.com/NillionNetwork/nada-numpy/pull/53).
