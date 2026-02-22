import numpy as np 

import numpy as np
# initialize inputs, wheights and biases 
inputs = np.array([0.05, 0.10])

b1 = 0.5
b2 = 0.7

W1 = np.random.uniform(-0.5, 0.5, size=(2, 2))
W2 = np.random.uniform(-0.5, 0.5, size=(2, 2))

# Tanh activation function 
def tanh_activation(x):
    return np.tanh(x)

net_h = np.dot(inputs, W1) + b1
out_h = tanh_activation(net_h)

net_o = np.dot(out_h, W2) + b2
out_o = tanh_activation(net_o)

print("--- Network Configuration ---")
print(f"Inputs: {inputs}")
print(f"Bias 1: {b1} | Bias 2: {b2}")
print(f"\nRandomized Weights (Input -> Hidden):\n{W1}")
print(f"\nRandomized Weights (Hidden -> Output):\n{W2}")

print("\n--- Network Results ---")
print(f"Hidden Layer Output: {out_h}")
print(f"Final Network Output: {out_o}")
