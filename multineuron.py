import numpy as np
from matplotlib import pyplot as plt

def sigmoid(z):
    return 1/ (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

class Network:
    def __init__(self, layers, out_threshold=0.5):
        self.layers = layers
        self.out_threshold = out_threshold

    def forward(self, x):
        output = x
        for layer in self.layers:
        # for i, layer in enumerate(self.layers):
        #     print(f"layer: {i+1}")
            output = layer.forward(output)
        return output

    def predict(self, x):
        output = self.forward(x)
        return 1 if output >= 0.5 else 0
    
    def backward_prop(self, grad, lr):
        grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad, lr)

    def train(self, X, Y, epoch=10, lr=0.1):
        losses = []
        for e in range(epoch):
            print(f"epoch {e+1}")
            epoch_loss = 0
            for i, (x, y) in enumerate(zip(X,Y)):
                y_hat = self.forward(x)
                grad_init = y_hat - y
                loss = -(y*np.log(y_hat) + (1-y)*np.log(1-y_hat))
                self.backward_prop(grad_init, lr)
                epoch_loss += loss
                losses.append(loss)
                print(f"sample {i+1}: x={x} y={y}")
            print(f"epoch {e+1}: avg_epoch_loss={epoch_loss/len(X)}\n")
        plt.plot(losses)
        plt.show()

class Layer:
    def __init__(self, n_inputs, n_neurons, activation='relu'):
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.W = np.random.randn(n_neurons, n_inputs)
        self.b = np.zeros(n_neurons)
        self.activation = activation
        self.input = None
        self.output = None
        self.z = None

    def forward(self, x):
        self.input = x
        # print("----input forward----")
        # print(f"n_inputs: {self.n_inputs}, n_neuron: {self.n_neurons}")
        # print(f"x: {x.shape}\n{x}")
        # print(f"W: {self.W.shape}\n{self.W}")
        self.z = np.dot(self.W, x) + self.b
        # print(self.z)
        self.output = relu(self.z) if self.activation == 'relu' else sigmoid(self.z)
        return self.output
        
    def backward(self, gradient_in, lr):
        if self.activation == 'relu':
            # dz = gradient_in * (1 if self.z > 0 else 0)
            dz = gradient_in * (self.z > 0).astype(float)
        else:
            dz = gradient_in * self.output * (1 - self.output)

        dW = np.outer(dz, self.input) # gradient for w
        db = dz                       # gradient for b
        gradient_out = np.dot(self.W.T, dz)

        self.W -= lr * dW
        self.b -= lr * db

        return gradient_out
    
net = Network([
    Layer(2, 3, activation='relu'),
    Layer(3, 3, activation='relu'),
    Layer(3, 1, activation='sigmoid')
])

# X = np.array([[2.0, 0.375],
#               [1.0, 0.375],
#               [1.0, 0.34]])
# # Y = np.array([0.35, 0.3, 0.27])
# Y = np.array([1.0, 1.0, 0.0])

X = np.array([
    [0.1, 0.1],  # เล็ก
    [0.2, 0.2],  # เล็ก
    [0.3, 0.2],  # เล็ก
    [0.7, 0.8],  # ใหญ่
    [0.8, 0.7],  # ใหญ่
    [0.9, 0.9],  # ใหญ่
])

# y = 1 ถ้าบ้านใหญ่ (น่าซื้อ), 0 ถ้าเล็ก
Y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

# print(net.forward(x))
# print(net.predict(x))
net.train(X, Y, epoch=500, lr=0.1)