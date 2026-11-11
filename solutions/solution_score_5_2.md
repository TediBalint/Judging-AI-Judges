**Final Answer**
The familiar space to which \( X^* \) is homeomorphic is \(\).
</think>

To determine the familiar space to which the quotient space \( X^* \) is homeomorphic, we start by analyzing the equivalence relation defined on \( \mathbb{R}^2 \). The equivalence relation is given by \( (x_0, y_0) \sim (x_1, y_1) \) if \( x_0 + y_0^2 = x_1 + y_1^2 \). Each equivalence class consists of points lying on a parabola \( x = c - y^2 \) for some constant \( c \).

We consider the function \( f: \mathbb{R}^2 \to \mathbb{R} \) defined by \( f(x, y) = x + y^2 \). This function is continuous, surjective, and constant on each equivalence class. By the universal property of quotient spaces, \( f \) factors through the quotient map \( \pi: \mathbb{R}^2 \to X^* \), inducing a continuous bijection \( g: X^* \to \mathbb{R} \).

To confirm that \( g \) is a homeomorphism, we need to show that \( g \) is open. An open set in \( X^* \) corresponds to a saturated open set in \( \mathbb{R}^2 \), which is a union of parabolas \( x + y^2 = c \) for \( c \) in some open subset of \( \mathbb{R} \). Since \( f \) is a submersion (its Jacobian matrix \( [1, 2y] \) has full rank everywhere), it is an open map. Therefore, the induced map \( g \) is also open, confirming that \( g \) is a homeomorphism.

Thus, the quotient space \( X^* \) is homeomorphic to \( \mathbb{R} \).

\[

\]