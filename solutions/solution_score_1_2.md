**Final Answer**
The testing procedure uses 43 servants by assigning each bottle a unique 43-bit identifier and having each servant test a specific bit. The result is the bitwise OR of the two poisoned bottles, which uniquely identifies them. The answer is .
</think>

To determine the testing procedure that uses exactly 43 servants to identify two poisoned bottles out of 1000, we can use the following approach:

1. **Binary Representation and OR Operation**: Each bottle is assigned a unique 43-bit binary identifier. The key idea is that the bitwise OR of the identifiers of the two poisoned bottles will uniquely identify them. Since there are 1000 bottles, we need to ensure that the OR of any two identifiers is unique.

2. **Servants as Bit Positions**: Each servant corresponds to a specific bit position in the 43-bit binary number. For each bottle, if the bit at a servant's position is 1, the servant drinks from that bottle. 

3. **Testing and Result Interpretation**: After the experiment, the set of dead servants corresponds to the bitwise OR of the identifiers of the two poisoned bottles. Since all pairwise ORs of the 43-bit identifiers are unique, this result can be used to uniquely determine the two poisoned bottles.

4. **Existence of Unique ORs**: The number of possible OR results (2^43) is much larger than the number of possible pairs of poisoned bottles (C(1000, 2) = 499,500). By the pigeonhole principle, there exists a set of 43-bit identifiers such that all pairwise ORs are unique.

Thus, the testing procedure involves assigning each bottle a unique 43-bit identifier, having each servant test a specific bit position, and using the OR result to identify the two poisoned bottles. The required number of servants is .