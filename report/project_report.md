# Neural Network Optimisation, CNN Classification and Planning Logic

## 1. Genetic Algorithm for Neural Architecture Search

### Objective

The first part of the project uses a genetic algorithm to search for effective neural network architectures for a speech/vowel classification task. Candidate neural networks are encoded as genomes, evaluated using validation accuracy, and evolved across generations using selection, crossover, and mutation.

### Best Architecture Identified

The best-performing architecture identified during the search was a compact feedforward neural network:

```text
Hidden layer: 128 neurons
Activation: ReLU
Dropout: 0.2
```

The selected architecture reached a validation accuracy of approximately **0.4680** during evaluation. The final model was saved as `best_net.pth` for separate validation using the best-network evaluation script.

### Genome Representation

Each candidate architecture is represented as a list of dictionaries. Each dictionary describes one neural network layer using configurable architectural choices:

| Component | Description |
|---|---|
| `num_neurons` | Number of neurons in the layer |
| `activation` | Activation function used by the layer |
| `dropout_rate` | Dropout probability, or `None` if dropout is not applied |
| `max_n_layers` | Maximum number of hidden layers allowed in an architecture |

This representation makes the search process flexible, because different combinations of neurons, activation functions, dropout rates, and layer counts can be explored automatically.

### Selection

Candidate architectures are ranked using validation accuracy. The highest-performing individuals are selected as parents for the next generation, allowing stronger architectures to contribute more directly to future candidates.

### Crossover

Uniform crossover is used to combine parent genomes. For each layer, the child architecture randomly inherits the configuration from one of the parents. If the parents have a different number of layers, the additional layer may be inherited with a 50% probability. This allows both shallow and deeper architectures to remain possible during evolution.

### Mutation

Mutation introduces random changes into a genome after crossover. A mutation may alter the number of neurons, activation function, or dropout rate for a layer. This helps the genetic algorithm continue exploring the search space instead of only exploiting architectures that already performed well.

### Hyperparameter Decisions

The search space was narrowed after observing early results:

| Hyperparameter | Final Range / Choice | Rationale |
|---|---|---|
| Maximum layers | 3 | More than 3 layers increased the risk of overfitting and runtime cost |
| Neurons per layer | 64, 128, 256 | Smaller values were rarely selected by strong architectures |
| Activation functions | ReLU | ReLU was consistently preferred during the search |
| Dropout | `None`, 0.1, 0.2, 0.3 | Dropout helped control overfitting but did not show one universally dominant value |

A dynamic mutation-rate strategy was also explored. The mutation rate starts higher to encourage exploration and decreases over generations to encourage convergence. In practice, the observed difference between fixed and dynamic mutation rates was limited because the total number of generations was small and the final generations used zero mutation to stabilise convergence.

### Observations

The genetic algorithm was able to explore several valid architectures, but the search was constrained by runtime and computational cost. A larger population size and more generations would likely provide a better view of the search space and may improve the reliability of convergence.

## 2. CNN Classification with Fashion-MNIST

### Objective

The second part of the project implements a convolutional neural network for multi-class image classification using the Fashion-MNIST dataset.

### Model Architecture

The CNN uses two convolutional layers, two max-pooling layers, and fully connected layers before the final output layer:

```text
Input: 28 x 28 grayscale image
Conv2D: 1 → 32 channels, kernel size 5
ReLU
MaxPool2D
Conv2D: 32 → 64 channels, kernel size 5
ReLU
MaxPool2D
Fully connected: 64 * 4 * 4 → 1024
ReLU
Fully connected: 1024 → 256
ReLU
Output layer: 256 → 10 classes
```

Xavier initialisation is applied to convolutional and fully connected layers to improve the starting distribution of weights.

### Loss Function

The model uses `nn.CrossEntropyLoss`, which is suitable for multi-class classification. It combines softmax and negative log-likelihood loss, allowing the model to optimise directly from raw class logits.

For a batch of samples, the cross-entropy loss can be represented as:

```text
Loss = -(1 / N) * Σ Σ y_ij log(p_ij)
```

Where:

| Symbol | Meaning |
|---|---|
| `N` | Number of samples |
| `C` | Number of classes |
| `y_ij` | True class indicator |
| `p_ij` | Predicted probability for class `j` |
| `z_ij` | Raw model logit for class `j` |

The gradient with respect to the class score is:

```text
∂L / ∂z_ij = p_ij - y_ij
```

This means the model updates weights based on the difference between the predicted probability and the true class label.

### Results

The CNN achieved the following results:

| Metric | Value |
|---|---:|
| Final training accuracy | 0.9923 |
| Final validation accuracy | 0.9154 |
| Average training accuracy | 0.9561 |
| Average validation accuracy | 0.9032 |

### Training Behaviour

Training accuracy increased rapidly during the early epochs, showing that the CNN quickly learned useful image patterns. Validation accuracy also improved early, but plateaued sooner than training accuracy.

Later in training, the training loss continued to decrease while validation loss increased. This suggests overfitting: the model became increasingly specialised to the training set and less able to improve on unseen validation data.

## 3. Planning Logic

### Objective

The final part of the project models a simple robotic planning problem involving preparing an apple. The scenario is represented using preconditions, effects, first-order logic, conjunctive normal form, and linear temporal logic.

### Actions

The planning task is built around the following actions:

1. Take the apple
2. Peel the apple
3. Cut the apple
4. Put down the knife
5. Add the chopped apple to a container

### Preconditions and Effects

| Action | Preconditions | Effects |
|---|---|---|
| Take apple | Apple is available | Apple is in hand and no longer available |
| Peel apple | Apple is clean, unpeeled, in hand, and knife is in hand | Apple becomes peeled |
| Cut apple | Apple is peeled, uncut, in hand, and knife is in hand | Apple becomes cut |
| Put down knife | Knife is in hand and cutting is complete | Knife is no longer in hand |
| Add apple to container | Apple is cut, peeled, in hand, and container is empty | Container contains the apple |

### First-Order Logic Examples

Taking the apple:

```text
available(apple) → in_hand(apple) ∧ ¬available(apple)
```

Peeling the apple:

```text
is_clean(apple) ∧ ¬is_peeled(apple) ∧ in_hand(apple) ∧ in_hand(knife) → is_peeled(apple)
```

Cutting the apple:

```text
is_peeled(apple) ∧ ¬is_cut(apple) ∧ in_hand(apple) ∧ in_hand(knife) → is_cut(apple)
```

Adding the apple to the container:

```text
is_cut(apple) ∧ in_hand(apple) ∧ empty(container) → contains(container, apple) ∧ ¬in_hand(apple) ∧ ¬empty(container)
```

### CNF Conversion Example

For the peeling action:

```text
(is_clean(apple) ∧ ¬is_peeled(apple) ∧ in_hand(apple) ∧ in_hand(knife)) → is_peeled(apple)
```

Using the implication rule:

```text
A → B ≡ ¬A ∨ B
```

The expression becomes:

```text
¬is_clean(apple) ∨ ¬is_peeled(apple) ∨ ¬in_hand(apple) ∨ ¬in_hand(knife) ∨ is_peeled(apple)
```

### Linear Temporal Logic

The action sequence can also be represented using temporal logic, where `G` means “always” and `X` means “next state”.

Taking the apple:

```text
G(available(apple) → X(in_hand(apple) ∧ ¬available(apple)))
```

Peeling the apple:

```text
G((in_hand(apple) ∧ is_clean(apple) ∧ ¬is_peeled(apple) ∧ in_hand(knife)) → X(is_peeled(apple)))
```

Cutting the apple:

```text
G((in_hand(apple) ∧ is_peeled(apple) ∧ ¬is_cut(apple) ∧ in_hand(knife)) → X(is_cut(apple)))
```

Adding the apple to the container:

```text
G((in_hand(apple) ∧ is_cut(apple) ∧ empty(container)) → X(contains(container, apple) ∧ ¬in_hand(apple) ∧ ¬empty(container)))
```

## Conclusion

This project combines practical neural network experimentation with symbolic AI reasoning. The neural network sections demonstrate architecture search, model training, evaluation, and overfitting analysis, while the planning section demonstrates how actions and world states can be represented formally using logic.
