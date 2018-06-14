In the exercise we used the sparse autoencoder we created earlier to train on the MNIST data, but this time we only trained the autoencoder on the numbers 5-9. Then, we had to train half of the 0-4 numbers using softmax regression and tested our weights the other half of the 0-4 numbers. We used the weights from our autoencoder in our softmax classifier with a hidden layer consisting of 200 nodes. In summary, our autoencoder consisted of an input layer (m, 784), a hidden layer (m, 200), and an output layer (m, 784). Our SoftMax regression had an input layer (m, 784), middle layer (m, 200), and an output layer (m, 5). Here our a2 was calculated using the weights from the autoencoder. This is what the max activations look like for 196 out of the 200 nodes for our autoencoder. We used a lambda of 3e-3, beta of 3, and rho of 0.1.

![]()

Then, We ran multiple lambda values for our softmax classifier and these were the results for the average accuracies:

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/AvgAccDiffLambdaBeta0.5Softmax0-4.png)
