In the exercise we used the sparse autoencoder we created earlier to train on the MNIST data, but this time we only trained the autoencoder on the numbers 5-9. Then, we had to train half of the 0-4 numbers using softmax regression and tested our weights the other half of the 0-4 numbers. We used the weights from our autoencoder in our softmax classifier with a hidden layer consisting of 200 nodes. In summary, our autoencoder consisted of an input layer (m, 784), a hidden layer (m, 200), and an output layer (m, 784). Our SoftMax regression had an input layer (m, 784), middle layer (m, 200), and an output layer (m, 5). Here our a2 was calculated using the weights from the autoencoder. This is what the max activations look like for 196 out of the 200 nodes for our autoencoder. We used a lambda of 3e-3, beta of 3, and rho of 0.1.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/finalWeightsRho0.1Lambda0.003Beta3.0Size60000HL200FULLsae.png)

Then, We ran multiple lambda values for our softmax classifier and these were the results for the average accuracies:

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/AvgAccDiffLambdaBeta0.5Softmax0-4.png)

Here are what the accuracies of each individual number were:

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/NumAccDiffLambdaBeta0.5Softmax0-4.png)

We then decided to use the entire MNIST data set to train both our sparse autoencoder and softmax classifier and tested them on the provided MNIST testing set. We ran our autoencoder through multiple lambda values, picked out the best value, tested different beta values with that lambda value, picked out the best values, and used the weights generated from them in our SoftMax classifier. Our rho value stayed the same with a value of 0.1. Here are the max activations from different lambda values (These were done with a beta value of 3).

![](https://github.com/SummerBigData/MattRepo/blob/master/StanfordSelfTaughtLearning/images/DiffLambdaBeta3.png)

We picked a lambda value of 3e-3 as the best one. Using this value here are the max activations from different beta values. We picked a beta value of 0.5 as the best one.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/Lambda0003DiffBetas.png)

We ran our softmax classifier with the weights obtained from these values and here is the average accuracy:

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/AvgAccDiffLambdaBeta0.5SoftmaxMNIST.png)

Here are what the accuracies of each individual number were:

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/StanfordSelfTaughtLearning/images/NumAccDiffLambdaBeta0.5SoftmaxMNIST.png)