import random


class NeuralNetwork:
    def __init__(self):
        self.fitness = 0.0
        self.initialize_weights()

    def initialize_weights(self):
        self.weights1 = []
        self.weights2 = []
        self.weights3 = []

        for _ in range(64):
            my_weights = [
                random.uniform(-1, 1)
                for _ in range(84)
            ]
            self.weights1.append(my_weights)

        for _ in range(32):
            my_weights = [
                random.uniform(-1, 1)
                for _ in range(64)
            ]
            self.weights2.append(my_weights)

        for _ in range(7):
            my_weights = [
                random.uniform(-1, 1)
                for _ in range(32)
            ]
            self.weights3.append(my_weights)

        self.bias1 = [
            random.uniform(-1, 1)
            for _ in range(64)
        ]

        self.bias2 = [
            random.uniform(-1, 1)
            for _ in range(32)
        ]

        self.bias3 = [
            random.uniform(-1, 1)
            for _ in range(7)
        ]

    def activate(self, x):
        return x / (1 + abs(x))

    def forward_layer(
        self,
        inputs,
        weights,
        biases,
        activate=True,
    ):
        outputs = []

        for neuron_index in range(len(weights)):
            neuron_weights = weights[neuron_index]
            weighted_sum = biases[neuron_index]

            weighted_sum += sum(
                input_value * weight
                for input_value, weight
                in zip(inputs, neuron_weights)
            )

            if activate:
                weighted_sum = self.activate(weighted_sum)

            outputs.append(weighted_sum)

        return outputs

    def forward(self, inputs):
        if len(inputs) != 84:
            raise ValueError(
                f"Expected 84 inputs, got {len(inputs)}"
            )

        hidden1 = self.forward_layer(
            inputs,
            self.weights1,
            self.bias1,
        )

        hidden2 = self.forward_layer(
            hidden1,
            self.weights2,
            self.bias2,
        )

        return self.forward_layer(
            hidden2,
            self.weights3,
            self.bias3,
            activate=False,
        )

    def crossover(self, other, entropy=0.02):
        child = NeuralNetwork()

        for i in range(64):
            for j in range(84):
                if random.random() < entropy:
                    child.weights1[i][j] = random.uniform(-1, 1)
                else:
                    child.weights1[i][j] = random.choice([
                        self.weights1[i][j],
                        other.weights1[i][j],
                    ])

        for i in range(32):
            for j in range(64):
                if random.random() < entropy:
                    child.weights2[i][j] = random.uniform(-1, 1)
                else:
                    child.weights2[i][j] = random.choice([
                        self.weights2[i][j],
                        other.weights2[i][j],
                    ])

        for i in range(7):
            for j in range(32):
                if random.random() < entropy:
                    child.weights3[i][j] = random.uniform(-1, 1)
                else:
                    child.weights3[i][j] = random.choice([
                        self.weights3[i][j],
                        other.weights3[i][j],
                    ])

        child.bias1 = [
            random.uniform(-1, 1)
            if random.random() < entropy
            else random.choice([
                self.bias1[i],
                other.bias1[i],
            ])
            for i in range(64)
        ]

        child.bias2 = [
            random.uniform(-1, 1)
            if random.random() < entropy
            else random.choice([
                self.bias2[i],
                other.bias2[i],
            ])
            for i in range(32)
        ]

        child.bias3 = [
            random.uniform(-1, 1)
            if random.random() < entropy
            else random.choice([
                self.bias3[i],
                other.bias3[i],
            ])
            for i in range(7)
        ]

        child.fitness = 0.0

        return child