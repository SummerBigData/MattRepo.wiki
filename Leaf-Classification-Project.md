For my project I am working on leaf classification in Kaggle. There are four files provided to download: a training set, a testing set, images of each leaf, and an example submission that shows the format to submit the results in. There are a total of 1584 images of leaves and 99 different species of leaves. This means there are 16 leaves per species, 10 of each species were put into the training set while the other 6 were put into the testing set. The training set given did not consist of images, it consisted of statistics associate with each leaf. It has an id unique to each leaf, the species the leaf belongs to, 64 attribute vectors for the margin feature (shape contiguous descriptor), 64 attribute vectors for the shape feature (ﬁne-scale margin histogram) and 64 attribute vectors for the texture feature (interior texture histogram) for each leaf. The test set consists of the same things as the training set except it does not include the name of the species that a leaf belongs to. Here is what the provided table looks like for the training set.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/data_provided/SampleofSet2.png)

The images of each leaf are titled after the corresponding id in the training and testing sets. It should be noted that the dimensions of each leaf image is different from one another. Also, the images consist of a black leaf on a white background. It seems that other than making sure 10 leaves per species were put into the training set and 6 leaves per species were put into the testing set the leaves were chosen at random to be taken for the complete set (Complete set meaning when both of the data sets are combined). It also seems that the leaves are randomly distributed in all of the data sets provided. Here are what some of the leaves look like and their corresponding species name.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/9Species-1.jpg)

I decided to use SoftMax regression first and see how accurate I could be with only that. This involved using only the data given to me in the training set and not using the images at all. I used three hidden layers, the first one being size 400, second one size 280, and third one size 140. There was a dropout after each hidden layer. It ran for a total of 299 epochs and I used a batch size of 10. My val_loss was 0.00793 and I received a Kaggle score of 0.03473 which put me around the 460 spot on the public leaderboards. I want to try to use larger hidden layer sizes, but when I submit jobs to the supercomputer keras doesn't seem to run properly and I receive horrible results. Thus, that is currently on hold. Additionally, here is the structure of my softmax classifier.

![](https://github.com/SummerBigData/MattRepo/blob/master/LeafClassification/modelSoftmax.png)

Now, I am trying to set up a CNN and utilize the images given to see if I can get better results. I want to merge this with my SoftMax classifier. The main problem currently is the different dimensions each picture has. This means I have to resize each image to the same dimensions, which can be a problem since some images are very wide, or long, and some are nearly square. First, I used SciPy's image resize function by finding the smallest dimension in the entire set of images and trying to downscale the rest of the images to that dimension. This lead to issues, since I failed to rescale the images correctly. After not figuring how to fix the issues (I didn't realize my rescaling was the issue) I went to the discussion board for the competition to see other people's method of resizing the images. I find a method used by AbhijeetMulgund that works well with resizing the images. Here is a link to the discussion I read through.

[https://www.kaggle.com/abhmul/keras-convnet-lb-0-0052-w-visualization/notebook](https://www.kaggle.com/abhmul/keras-convnet-lb-0-0052-w-visualization/notebook)

Here's some of the leaves rescale to dimensions (96, 96).

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoin.png)

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoin2.png)

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoinImage6.png)

As we can see, AbhijeetMulgund's method scales the dimensions correctly, but we loose the structure of the leaves at the current dimensions. I went back and fixed my rescaling issue when I used Scipy's image resize function and found our images to match up. So, to combat this problem I just increased the dimensions.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/ComparisonsofImage6.jpg)

It should be noted that the dimensions of the original image are (331, 771). Looking at the different species of leaves my main concern is using a lower dimension image since some of them look very identical.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/verySimilar.jpg)

I then displayed the images of three different species that are in the training set to see how the shape of each the leaves change.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/3Spieces.jpg)