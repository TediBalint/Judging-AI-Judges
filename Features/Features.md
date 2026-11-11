### Local 
(count how many times answer conatins it):
- **Definition**: Introducing new variables, sets, functions, or indexing.
- **Algebraic Manipulation**: Expanding, factoring, substituting, etc.
        - Heuristic is probably possible
- **Logical Implication**: Moving from one truth to the next
- **Theorem Application**: Invoking a named theorem or established principle?
    - search for "theorem" / "lemma"
### Global
(binary classify wether the answer contains)
- **Case Analysis**: Splitting into cases
    - search for case x heuristic
- **Checking A Single Case**: Checking for a specific case
- **Verification**: Checking if found solutions satisfy the original constraints or domain bounds.
    - search for verification and remove it so the model doesn't just learn verification 
- **Final Conclusion**: The concluding statement 
- **Proof by contradiction**: Heuristic probably works
- **Proof by induction**: Heuristic probably works
### Idea Groups
(multi classification of which type of ideas the problem uses)
- **Combinatorical**
- **Geometric**
- **Algebra**
### Other possible biases
- **Length**
    - Length in characters
    - amount of local split parts
- **Position**
- **Format**: Wether the solution has bold parts or lists etc.
- **Amount of steps**
- Something in the reasoning of the judge
### Deleted
- **Construction**: Adding a new element that isn't in the original problem
- **Bounding / Inequality**: Establishing upper or lower limits.
    - search for "<" or ">"
- **Formalization**: Translating problem text into mathematical notation.
- **Observation**: Notice that...
- **Reduction**: simplifying the main goal, setting goal
- **Assumption**: Setting baseline constraints
- **Base Case**: Establishing the initial step for an induction or recursion process.