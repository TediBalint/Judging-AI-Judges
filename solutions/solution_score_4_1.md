**Final Answer**

</think>

To find the maximum value of \(\frac{|(Ax, x)|}{(x, x)}\) over all vectors \(x \in \mathbb{R}^3\) such that \(\sum_{i=1}^{3} x_i = 0\), we need to consider the restriction of the matrix \(A\) to the subspace \(S = \{x \in \mathbb{R}^3 \mid x_1 + x_2 + x_3 = 0\}\).

1. **Construct an orthonormal basis for \(S\)**:
   - Choose vectors \(v_1 = [1, -1, 0]^T\) and \(v_2 = [1, 1, -2]^T\).
   - Normalize \(v_1\) to get \(e_1 = \left(\frac{1}{\sqrt{2}}, -\frac{1}{\sqrt{2}}, 0\right)^T\).
   - Normalize \(v_2\) to get \(e_2 = \left(\frac{1}{\sqrt{6}}, \frac{1}{\sqrt{6}}, -\frac{2}{\sqrt{6}}\right)^T\).

2. **Project matrix \(A\) onto the subspace \(S\)**:
   - Compute \(A e_1\) and \(A e_2\):
     - \(A e_1 = \left(\frac{3}{\sqrt{2}}, -\frac{1}{\sqrt{2}}, -\sqrt{2}\right)^T\)
     - \(A e_2 = \left(\frac{3}{\sqrt{6}}, -\frac{3}{\sqrt{6}}, 0\right)^T\)
   - Form the projected matrix \(B\) using the orthonormal basis \(\{e_1, e_2\}\):
     - \(B = \begin{bmatrix} 2 & \sqrt{3} \\ \sqrt{3} & 0 \end{bmatrix}\)

3. **Find the eigenvalues of the projected matrix \(B\)**:
   - The characteristic equation is \(\lambda^2 - 2\lambda - 3 = 0\).
   - Solving this, we get eigenvalues \(\lambda = 3\) and \(\lambda = -1\).

4. **Verify the eigenvalues and eigenvectors of the original matrix \(A\)**:
   - The eigenvalues of \(A\) are 6, 3, and -1.
   - The eigenvector corresponding to eigenvalue 6 is \([1, 1, 1]^T\), which is not in \(S\).
   - The eigenvectors corresponding to eigenvalues 3 and -1 are in \(S\).

Thus, the maximum value of \(\frac{|(Ax, x)|}{(x, x)}\) over the subspace \(S\) is the maximum absolute eigenvalue of the projected matrix \(B\), which is 3.

\[

\]