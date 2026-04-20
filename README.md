

Problem Title: The Self-Pruning Neural Network

1. Theoretical Analysis: L1 Regularization on Sigmoid Gates
The core objective of this implementation is to transition model pruning from a post-training heuristic to a dynamic, differentiable optimization process during the active training phase. This is achieved by augmenting standard linear transformations with learnable gate_scores, which are passed through a Sigmoid activation function to produce scalars bounded between 0 and 1.
Applying an L1 penalty to these sigmoid-activated gates is a deliberate engineering choice to encourage structural sparsity for the following reasons:
●	Geometric Sparsity Induction: While L2 regularization (weight decay) suppresses parameter values, the L1 norm's absolute-value geometry creates a multi-dimensional hyper-diamond constraint boundary. In high-dimensional spaces, the contours of the primary classification loss intersect this geometry predominantly at its sharp vertices, which lie precisely on the coordinate axes. This naturally drives a significant subset of gate values to exactly zero.
●	Competitive Dynamics (The Survival Struggle): The total loss formulation—Total Loss = Classification Loss + λ * Sparsity Loss—creates a competitive environment. For a specific connection to survive, its contribution to reducing prediction error must mathematically exceed the constant destructive pressure exerted by the λ hyperparameter.
●	Asymptotic Locking: Using Sigmoid gates introduces a parameter-specific learning rate scaling factor. As the L1 penalty pushes a gate toward zero, the sigmoid derivative also decays to zero, effectively "locking" the weight in an irreversibly pruned state within the zero-gradient asymptotic tail of the sigmoid curve.

2. Experimental Results Summary
The network was evaluated on the CIFAR-10 dataset across three distinct regularization regimes to analyze the trade-off between representational density and classification accuracy.
Lambda (λ)	Test Accuracy	Sparsity Level (%)
 
0.0001 (Low)	56.20%	45.54%
0.001 (Medium)	52.27%	97.69%
0.005 (High)	47.40%	99.83%

3. Gate Distribution Analysis
Following the specifications for a successful result, the final gate distribution for the high-sparsity model (λ = 0.005) exhibits a distinct bimodal characteristic.
●	Primary Spike at 0: A massive frequency spike at the 0.0 coordinate represents the 99.83% of connections that were successfully neutralized and effectively removed from the computational graph.
●	Secondary Cluster: A smaller cluster of values away from 0 represents the "essential" connections that possessed sufficient gradient signal to survive the regularization pressure.
4. Implementation Methodology for CPU Performance

To adhere to industry-standard engineering practices in a CPU-constrained environment, the following architectural patterns were implemented :
●	Stateful Collector Paradigm: Caching pointers to gate_scores during initialization to avoid expensive O(N) tree traversals during high-frequency training steps.
●	Memory Optimization: Utilizing set_to_none=True during gradient zeroing and torch.inference_mode() during evaluation to minimize memory write operations and disable redundant view tracking.
