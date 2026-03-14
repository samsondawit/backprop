# Gradient Descent Studio

This folder now contains a self-contained interactive teaching tool for explaining:

- linear regression as the simplest neural network
- hidden layers and matrix multiplication
- mean squared error loss
- derivatives, gradients, and gradient descent
- backpropagation in a tiny neural network

## Files

- `index.html`: app shell
- `styles.css`: layout and visual design
- `app.js`: model math, rendering, and interactions

## Run it

You can either open `index.html` directly in a browser or serve the folder locally:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000`.

## How to use it in class

1. Start in `Linear Regression`.
2. Click around the loss landscape to place the model in a bad spot.
3. Use `Single step` to show how the gradient picks a downhill direction.
4. Switch to `Tiny Neural Network` to introduce hidden layers and backprop.
5. Use the selected sample slider to follow one example moving through the network.
