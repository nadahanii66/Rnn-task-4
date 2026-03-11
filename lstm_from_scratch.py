import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

W_f = np.array([[0.5]]); U_f = np.array([[0.6]]); b_f = np.array([0.1])
W_i = np.array([[0.4]]); U_i = np.array([[0.5]]); b_i = np.array([0.2])
W_c = np.array([[0.3]]); U_c = np.array([[0.4]]); b_c = np.array([0.0])
W_o = np.array([[0.6]]); U_o = np.array([[0.7]]); b_o = np.array([0.15])
W_y = np.array([[1.0]]); b_y = np.array([0.5])

h = np.array([[0.0]])
c = np.array([[0.0]])

inputs = [1.0, 2.0, 3.0, 4.0]

for t, x_val in enumerate(inputs, start=1):
    x = np.array([[x_val]])

    f = sigmoid(x @ W_f.T + h @ U_f.T + b_f)
    i = sigmoid(x @ W_i.T + h @ U_i.T + b_i)
    c_tilde = tanh(x @ W_c.T + h @ U_c.T + b_c)
    c = f * c + i * c_tilde
    o = sigmoid(x @ W_o.T + h @ U_o.T + b_o)
    h = o * tanh(c)

    print(f"t={t} | f={f[0,0]:.4f} | i={i[0,0]:.4f} | c~={c_tilde[0,0]:.4f} | c={c[0,0]:.4f} | o={o[0,0]:.4f} | h={h[0,0]:.4f}")

y_hat = h @ W_y.T + b_y
print(f"\nPredicted next value: {y_hat[0,0]:.4f}")
