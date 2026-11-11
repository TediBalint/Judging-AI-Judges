**Final Answer**

</think>

Given two square matrices \( A \) and \( B \) of the same order such that \( A^2 = I \) and \( B^2 = I \), where \( I \) is the identity matrix, and \( \det(A) + \det(B) = 0 \), we need to find the value of \( \det(A + B) \).

1. **Properties of Involutory Matrices**:
   - Since \( A^2 = I \) and \( B^2 = I \), both \( A \) and \( B \) are involutory matrices.
   - The determinants of such matrices must satisfy \( (\det(A))^2 = 1 \) and \( (\det(B))^2 = 1 \). Therefore, \( \det(A) \) and \( \det(B) \) can be either 1 or -1.
   - Given \( \det(A) + \det(B) = 0 \), one determinant must be 1 and the other -1.

2. **Key Matrix Manipulation**:
   - Consider the product \( A(A + B)B \):
     \[
     A(A + B)B = AAB + ABB = A^2B + AB^2 = IB + AI = B + A = A + B
     \]
   - Taking determinants on both sides:
     \[
     \det(A(A + B)B) = \det(A + B)
     \]
   - Using the property of determinants, this becomes:
     \[
     \det(A) \det(A + B) \det(B) = \det(A + B)
     \]

3. **Simplifying the Equation**:
   - Since \( \det(A) = -\det(B) \), let \( \det(A) = a \) and \( \det(B) = -a \) where \( a = \pm 1 \).
   - Substituting these values:
     \[
     a \det(A + B) (-a) = \det(A + B)
     \]
   - Simplifying, we get:
     \[
     -a^2 \det(A + B) = \det(A + B)
     \]
   - Since \( a^2 = 1 \), this reduces to:
     \[
     -\det(A + B) = \det(A + B)
     \]
   - This implies \( 2 \det(A + B) = 0 \), hence \( \det(A + B) = 0 \).

Thus, the value of \( \det(A + B) \) is \(\).