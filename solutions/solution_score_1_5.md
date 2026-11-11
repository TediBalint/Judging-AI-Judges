**Final Answer**

</think>

The given lambda calculus expression is:

\[ (\;(\lambda f.\lambda x. f(f(f(x))))\;(\lambda g.\lambda y.g(g(y))) \;)(\lambda x.x+1)(0) \]

We need to evaluate this step by step.

1. **Substitute the argument \((\lambda g.\lambda y.g(g(y)))\) into \((\lambda f.\lambda x. f(f(f(x))))\)**:
   - Let \( H = \lambda g.\lambda y.g(g(y)) \).
   - Applying \( H \) three times: \( H(H(Hx)) \).
   - Compute \( Hx \): \( \lambda y.x(x(y)) \).
   - Compute \( H(Hx) \): \( \lambda y.x(x(x(x(y)))) \).
   - Compute \( H(H(Hx)) \): \( \lambda y.x^8(y) \).

2. **Result of substitution**:
   - The expression reduces to \( \lambda x. \lambda y.x^8(y) \).

3. **Apply the resulting function to \((\lambda x.x+1)\)**:
   - Substitute \( x \) with \( \lambda x.x+1 \): \( \lambda y.(\lambda x.x+1)^8(y) \).

4. **Apply the resulting function to \(0\)**:
   - The function \( (\lambda x.x+1)^8(0) \) applies the successor function eight times to 0, resulting in \( 0 + 1 + 1 + \ldots + 1 \) (eight times), which is 8.

Thus, the final answer is:

\[

\]