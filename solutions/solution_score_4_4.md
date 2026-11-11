**Final Answer**

</think>

Player Q and Player A engage in a game where Q selects sets \( Q_i \subset \mathbb{R} \) and A responds by choosing \( A_i = Q_i \) or \( A_i = Q_i^c \). The goal of Q is to either make \( C(i) \) a singleton for some finite \( i \) or make \( C(\infty) \) empty. Player A wins if neither condition is met.

Key steps in determining the winning strategy:
1. **Player A's Strategy**: Player A can always choose \( A_i \) such that \( C(i) \) remains non-empty and not a singleton. This is achieved by ensuring that each choice maintains the intersection as an uncountable set.
2. **Uncountable Sets**: If \( C(i-1) \) is uncountable, Q cannot split it into two countable sets. Player A can always choose the subset (either \( Q_i \) or \( Q_i^c \)) that remains uncountable.
3. **Singleton Avoidance**: If Q presents a singleton set, Player A can exclude it, keeping the intersection uncountable. Since Q can only present countably many singletons, the intersection remains uncountable.
4. **Baire Category Theorem**: By choosing complements of nowhere dense sets, Player A can ensure the intersection is dense, hence non-empty.

Thus, Player A can always maintain a non-empty, uncountable intersection, preventing Q from winning. Therefore, Player A has a winning strategy.

\[

\]