**Final Answer**

</think>

To determine whether a graph with \( n \) vertices and \( e \) edges, where \( e > 100n \), always contains a path of length 100, we can use the Erdős–Gallai theorem. This theorem states that a graph with more than \(\frac{(k-1)(n-1)}{2}\) edges contains a path of length \( k \).

1. **Erdős–Gallai Theorem Application**:
   - For a path of length 100 (\( k = 100 \)), the threshold number of edges is \(\frac{99(n-1)}{2}\).
   - We need to check if \( e > 100n \) implies \( e > \frac{99(n-1)}{2} \).

2. **Comparison of Thresholds**:
   - We compare \( 100n \) and \(\frac{99(n-1)}{2}\):
     \[
     100n > \frac{99(n-1)}{2}
     \]
   - Simplifying this inequality:
     \[
     200n > 99(n - 1) \implies 200n > 99n - 99 \implies 101n > -99
     \]
   - This inequality holds for all \( n \geq 1 \).

3. **Implications**:
   - Since \( e > 100n \) implies \( e > \frac{99(n-1)}{2} \), by the Erdős–Gallai theorem, the graph must contain a path of length 100.
   - For \( n \leq 201 \), the condition \( e > 100n \) is impossible because the maximum number of edges in a simple graph is \(\frac{n(n-1)}{2}\), which is less than \( 100n \) for these \( n \). Thus, the statement is vacuously true for \( n \leq 201 \).

4. **Conclusion**:
   - For \( n > 201 \), \( e > 100n \) is possible, and the Erdős–Gallai theorem guarantees a path of length 100.
   - Therefore, the statement is true for all \( n \).

\[

\]