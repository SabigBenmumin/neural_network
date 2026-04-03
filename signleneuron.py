import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

class Neuron:
    #def __init__(self, n_inputs):
    def __init__(self, weights, bias):
        # สุ่ม weights และ bias ตอนเริ่มต้น
        #self.w = np.random.randn(n_inputs)
        #self.b = np.random.randn()
        self.w = weights
        self.b = bias
    
    def forward(self, x):
        z = np.dot(self.w, x) + self.b   # weighted sum
        return sigmoid(z)                  # activation


    def train(self, x, y, lr=0.1):
        y_hat = self.forward(x)
        error = y_hat - y
        self.w -= lr * error * x
        self.b -= lr * error
        loss = -( y*np.log(y_hat) + (1-y)*np.log(1-y_hat) )
        return loss

X = np.array([[0.5, 0.8],
              [0.1, 0.3],
              [0.9, 0.2]])
Y = np.array([1.0, 0.0, 1.0])
lrs = [0.1, 0.5, 1]
w = np.random.randn(2)
b = np.random.randn()

for lr in lrs:
    print(f"\nlr: {lr}")
    neuron = Neuron(w.copy(),b)
    for step in range(10):
        epoch_loss = 0
        for i, (x,y) in enumerate(zip(X,Y)):
            loss = neuron.train(x, y, lr)
            epoch_loss += loss
            print(f"sample {i}: x={x} y={y}")
        print(f"epoch {step}: avg loss = {epoch_loss/len(X)}")
        print(f"{"="*5} epoch {step+1} end {"="*5}")
