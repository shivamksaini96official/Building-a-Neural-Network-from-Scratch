---
type: 01FleetingNotes
title: Building A Neural Network from Scratch
description: null
tags: [AiEngineering]
coverImage: null
---

Reference: [Neural Network From Scratch](https://www.youtube.com/watch?v=A83BbHFoKb8)

## The Theory

Problem: MNIST image classification

- This is a 10 class classification problem

- Each image has 28x28 pixels

- Therefore, each training example (image) has 784 pixels in total

- Each pixel value is between 0 to 255, where 0 represents fully black and 255 represents fully white



#### Training dataset: bunch of images (10s of thousands)

You can download the training dataset file "train.csv", [here](https://www.kaggle.com/competitions/digit-recognizer/data?select=train.csv)

$$
Training \  Data \ (X) = \begin{bmatrix}\leftarrow X^{(1)} \rightarrow \\ \leftarrow X^{(2)} \rightarrow \\ \vdots \\ \leftarrow X^{(m)} \rightarrow \end{bmatrix}_{m\times n}^T = \begin{bmatrix} \uparrow & \uparrow & \uparrow & \dots & \uparrow \\ X^{(1)} & X^{(2)} & X^{(3)} & \dots & X^{(m)} \\ \downarrow & \downarrow & \downarrow & \dots & \downarrow \end{bmatrix}_{n \times m}
$$

We have 'm' images in the training data.

Each row is n=784 values [no. of pixels in each image]



#### Neural Network Architecture Used

1. Input layer has 784 nodes (number of pixels)

2. Two hidden layers with 10 nodes each

3. Output layer with 1 node



## Forward Propagation

#### Bird's eye view of the Forward Prop

$\large A_{784 \times 1}^{[0]} = X_{784 \times 1}$



$\large Z_{10 \times 1}^{[1]} = W_{10 \times 784}^{[1]} \ A_{784 \times 1}^{[0]} + B_{10 \times 1}^{[1]}$

$\large A_{10 \times 1}^{[1]} = \sigma(Z_{10 \times 1}^{[1]}) = ReLU \ (Z_{10 \times 1}^{[1]})$



$\large Z_{10 \times 1}^{[2]} = W_{10 \times 10}^{[2]} \ A_{10 \times 1}^{[1]} + B_{10 \times 1}^{[2]}$

$\large A_{10 \times 1}^{[2]} = Softmax \ (Z_{10 \times 1}^{[2]})$



#### Explained (as well as I could)

Now, each image in our training data $X$ is of the dimension (784 x 1) (assuming we are feeding one image at a time).

- Output coming from the input layer is the input itself, consider that to be $A^{[0]}$.

- Now let's come to our first hidden layer

    - Each node in our first hidden layer is connected with all the 784 nodes in the input layer.

    - And our hidden layer has 10 nodes in total and each node has a weight associated with it.

    - Therefore, the dimension of our weight vector $W^{[1]}$ is (10 x 784).

    - Also, each node has one bias value associated with it. Therefore, the dimension of our bias vector $B^{[1]}$ is (10 x 1).

- The first immediate output from our first hidden layer will be $Z^{[1]} = W^{[1]} \ A^{[0]} + B^{[1]}$

- But before feeding this output to the next hidden layer, we must apply a non-linear activation function (ReLU, sigmoid, tanh etc.) to it. Otherwise it will just be like linear regression.

- So the final output from our first hidden layer will be $A^{[1]} = \sigma(Z^{[1]}) = ReLU(Z^{[1]})$.

    - $ReLU(x) = max(0,x)$

    - $Sigmoid \ (x) = \frac{1}{1 + e^{-x}}$

- Now let's come to our second hidden layer

    - Similar as above, you can see that each node in our second hidden layer is connected with all 10 nodes of the previous hidden layer.

    - Each node out of the 10 nodes in our second hidden layer has a weight associated with it. So, our second weight vector $W^{[2]}$ has dimensions (10 x 10).

    - Similar as before, you can infer that our second bias vector $B^{[2]}$ has dimensions (10 x 1).

- So the immediate output from the second hidden layer is $Z^{[2]} = W^{[2]} \ A^{[1]} + B^{[2]}$.

- The final output from the second layer will non-linear activation function applied to $Z^{[2]}$

- As this is our final layer, we will use softmax as our non-linear activation function here.

    - Softmax function transforms the output values between 0 and 1 that sum to 1, making them interpretable as the likelihood of each class being the correct one.

    - This ensures that each output is a meaningful probability and can be directly compared to the true label to calculate the loss.

    - Say $Y = \begin{bmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{bmatrix}$, then $\large Softmax \ (Y) = \begin{bmatrix} \frac{e^{y_1}}{\sum e^{y_i}} \\ \frac{e^{y_2}}{\sum e^{y_i}} \\ \vdots \\ \frac{e^{y_n}}{\sum e^{y_i}} \end{bmatrix}$

    - Reference: Page 198 of Deep Learning (Goodfellow, Bengio, Courville):

        - *"Any time we wish to represent a probability distribution over a discrete variable with n possible values, we may use the softmax function. This can be seen as a generalization of the sigmoid function which was used to represent a probability distribution over a binary variable. Softmax functions are most often used as the output of a classifier, to represent the probability distribution over n different classes. More rarely, softmax functions can be used inside the model itself, if we wish the model to choose between one of n different options for some internal variable."*



## Backward Propagation

**Parameters Involved:**

1. $Layer \ 0 \to Input$

2.  $Layer \ 1 \to W^{[1]}, \ B^{[1]}$

3. $Layer \ 2 \to W^{[2]}, \ B^{[2]}$

4. $Layer \ 3 \to Output$

Therefore, need to optimize $W^{[1]}, B^{[1]}, W^{[2]}, B^{[2]}$.

The purpose of the back-prop is to optimize the values of the parameters. We start with the random values and the optimization is done using gradient descent.



#### How we optimize weights

- $W^{[1]} = W^{[1]} - \alpha \ dW^{[1]}$

- $B^{[1]} = B^{[1]} - \alpha \ dB^{[1]}$

- $W^{[2]} = W^{[2]} - \alpha \ dW^{[2]}$

- $B^{[2]} = B^{[2]} - \alpha \ dB^{[2]}$

Where, $\alpha$ is the learning rate, which we set, and $dW^{[i]} = \frac{\partial \mathcal{L}}{\partial W^{[i]}}$.

As this is the multi-class classification problem, we are using Cross Entropy Loss as our Loss function $\mathcal{L}$.

$\mathcal{L} = - \sum_{i=1}^n y_i \ log_n (\hat y_i)$

**How do we calculate the partial derivatives?**

We want to calculate $\frac{\partial \mathcal{L}}{\partial W^{[1]}}, \frac{\partial \mathcal{L}}{\partial W^{[2]}}, \frac{\partial \mathcal{L}}{\partial B^{[1]}}, \frac{\partial \mathcal{L}}{\partial B^{[2]}}$

Let's start with $\frac{\partial \mathcal{L}}{\partial W^{[2]}}$ :

- $\frac{\partial \mathcal{L}}{\partial W^{[2]}} = \frac{\partial \mathcal{L}}{\partial A^{[2]}} \ \frac{\partial \mathcal{A^{[2]}}}{\partial Z^{[2]}} \ \frac{\partial \mathcal{Z^{[2]}}}{\partial W^{[2]}}$

- The term $\frac{\partial \mathcal{L}}{\partial A^{[2]}} \ \frac{\partial \mathcal{A^{[2]}}}{\partial Z^{[2]}}$ comes down to $A^{[2]} - Y$, and term $\frac{\partial \mathcal{Z^{[2]}}}{\partial W^{[2]}}$ is nothing but $A^{[1]}$

- Therefore, $\frac{\partial \mathcal{L}}{\partial W^{[2]}} = (A^{[2]} - Y)\ A^{[1]T}$



As we are going to pass all $m$ images at once, we are going to take the average of the loss generated by each of the $m$ images, therefore using the chain rule:

- $dZ^{[2]} = A^{[2]} - Y$

- $dW^{[2]} = \frac{1}{m} \ dZ^{[2]} \ A^{[1]T} = \frac{1}{m} \ (A^{[2]}-Y) \ A^{[1]T}$

- $dB^{[2]} = \frac{1}{m} \sum dZ^{[2]} = \frac{1}{m} \sum (A^{[2]} - Y)$



- $dZ^{[1]} = W^{[2]T} \ dZ^{[2]} \odot ReLU'(Z^{[1]})$

- $dW^{[1]} = \frac{1}{m} \ dZ^{[1]} \ A^{[0]T}$

    - $= \frac{1}{m} \ W^{[2]T} dZ^{[2]} \odot ReLU'(Z^{[1]}) \ A^{[0]T}$

    - $= \frac{1}{m} \ W^{[2]T} (A^{[2]} - Y) \odot ReLU'(Z^{[1]}) \ A^{[0]T}$

- $dB^{[1]} = \frac{1}{m} \sum dZ^{[1]} = \frac{1}{m} \ \sum W^{[2]T} (A^{[2]} - Y) \odot ReLU'(Z^{[1]})$


