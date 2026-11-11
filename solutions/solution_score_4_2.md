**Final Answer**

</think>

Given the submanifold \( M = \{(x, y, z) \in \mathbb{R}^3 : x + y = 5, x + z = \cos^2 y\} \) and the point \( p = (5, 0, -4) \) on \( M \), we need to compute the pullback of the 1-form \( \omega = -\frac{1}{x} dy \) on \( S^1 \) through the map \( F: M \rightarrow S^1 \) defined by \( F(x, y, z) = \left( \frac{x}{\sqrt{x^2 + y^2}}, \frac{y}{\sqrt{x^2 + y^2}} \right) \), evaluated at the tangent vector \( v = (-C, C, C) \in T_{(5, 0, -4)} M \).

1. **Verification of the point \( p \) on \( M \)**:
   - \( x + y = 5 + 0 = 5 \)
   - \( x + z = 5 + (-4) = 1 = \cos^2 0 \)

2. **Check that \( v \) is a tangent vector**:
   - The gradients of the defining equations at \( p \) are \( (1, 1, 0) \) and \( (1, 0, 1) \).
   - The tangent vector \( v = (-C, C, C) \) satisfies both \( -C + C = 0 \) and \( -C + C = 0 \).

3. **Parametrization of \( M \)**:
   - Using \( y \) as a parameter, we get \( x = 5 - y \) and \( z = \cos^2 y - 5 + y \).
   - The parametrization \( \gamma(t) = (5 - t, t, \cos^2 t - 5 + t) \) gives the tangent vector \( (-1, 1, 1) \) at \( t = 0 \).

4. **Compute the differential \( F_* v \)**:
   - The map \( F \) in terms of \( t \) is \( F(5 - t, t, z) = \left( \frac{5 - t}{\sqrt{(5 - t)^2 + t^2}}, \frac{t}{\sqrt{(5 - t)^2 + t^2}} \right) \).
   - Differentiating \( F \circ \gamma \) at \( t = 0 \) gives the pushforward \( F_* v = (0, C/5) \).

5. **Apply the 1-form \( \omega \)**:
   - At \( F(p) = (1, 0) \), the 1-form \( \omega = -dy \).
   - Evaluating \( \omega \) on \( (0, C/5) \) gives \( -C/5 \).

Thus, the final answer is \(\).