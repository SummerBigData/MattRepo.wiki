For my project I am working on leaf classification in Kaggle. There are four files provided to download: a training set, a testing set, images of each leaf, and an example submission that shows the format to submit the results in. There are a total of 1584 images of leaves and 99 different species of leaves. This means there are 16 leaves per species, 10 of each species were put into the training set while the other 6 were put into the testing set. The training set given did not consist of images, it consisted of statistics associate with each leaf. It has an id unique to each leaf, the species the leaf belongs to, 64 attribute vectors for the margin feature (shape contiguous descriptor), 64 attribute vectors for the shape feature (ﬁne-scale margin histogram) and 64 attribute vectors for the texture feature (interior texture histogram) for each leaf. The test set consists of the same things as the training set except it does not include the name of the species that a leaf belongs to. Here is what the provided table looks like for the training set.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/data_provided/SampleofSet2.png)

The images of each leaf are titled after the corresponding id in the training and testing sets. It should be noted that the dimensions of each leaf image is different from one another. Also, the images consist of a black leaf on a white background. It seems that other than making sure 10 leaves per species were put into the training set and 6 leaves per species were put into the testing set the leaves were chosen at random to be taken for the complete set (Complete set meaning when both of the data sets are combined). It also seems that the leaves are randomly distributed in all of the data sets provided. Here are what some of the leaves look like and their corresponding species name.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/9Species-1.jpg)

I decided to use SoftMax regression first and see how accurate I could be with only that. This involved using only the data given to me in the training set and not using the images at all. I used three hidden layers, the first one being size 400, second one size 280, and third one size 140. There was a dropout after each hidden layer. It ran for a total of 299 epochs and I used a batch size of 10. My val_loss was 0.00793 and I received a Kaggle score of 0.03473 which put me around the 460 spot on the public leader board. I want to try to use larger hidden layer sizes, but when I submit jobs to the supercomputer keras doesn't seem to run properly and I receive horrible results. Thus, that is currently on hold. Additionally, here is the structure of my softmax classifier.

![](https://github.com/SummerBigData/MattRepo/blob/master/LeafClassification/modelSoftmax.png)

Additionally, I let my program run for more epochs while saving the weights only when my val_loss decreased and I obtained a final val_loss of 0.00286 and a Kaggle score of 0.02302. This puts me around the 260 spot on the public leader board. Later, I was able to find the problem with submitting jobs with my code. The batch size was too small which was causing my program to get terrible results. So, I was forced to increase my batch size which I have discovered will give me worse results. My best results with my three hidden layer network were obtained with a batch size of 10. When submitting a job with the same network I have to increase the batch size to 25 in order for it to run correctly. This has lead me to getting worse results than when I ran it in the terminal. After adjusting my neural network multiple times in an attempt to receive a better score I have been unsuccessful with the increased batch size.

Now, I am trying to set up a CNN (convolutional neural network) and utilize the images given to see if I can get better results. I want to merge this with my softmax classifier. The main problem currently is the different dimensions each picture has. This means I have to resize each image to the same dimensions, which can be a problem since some images are very wide, or long, and some are nearly square. First, I used SciPy's image resize function by finding the smallest dimension in the entire set of images and trying to downscale the rest of the images to that dimension. This lead to issues, since I failed to rescale the images correctly. I ended up using AbhijeetMulgund's method of rescaling and centering the image to get results that match my images with his. Here is a link to the discussion I read through.

[https://www.kaggle.com/abhmul/keras-convnet-lb-0-0052-w-visualization/notebook](https://www.kaggle.com/abhmul/keras-convnet-lb-0-0052-w-visualization/notebook)

Here's some of the leaves rescaled to dimensions (96, 96).

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoin.png)

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoin2.png)

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/osPathJoinImage6.png)

As we can see, our images are scaled correctly, but we loose the structure of the leaves at the current dimensions. I went back and fixed my rescaling issue when I used Scipy's image resize function and found our images to match up. So, to combat this problem I just increased the dimensions.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/ComparisonsofImage6.jpg)

It should be noted that the dimensions of the original image are (331, 771). Looking at the different species of leaves my main concern is using a lower dimension image since some of them look very identical.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/verySimilar.jpg)

I then displayed the images of three different species that are in the training set to see how the shape of each the leaves change.

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/3Spieces.jpg)

Also, I computed the cosine similarity between the images of each species to see how similar each one was. I did this by picking out the first picture of each species in the training set and computing the cosine similarity between it and the rest of the nine images. I then took the average of all nine similarities for each species. The larger the value the more similar the images are to each other. The results can be found [here](https://github.com/SummerBigData/MattRepo/blob/master/LeafClassification/cosine_similarities.txt). I decided to look at the images of species that had cosine similarities between .6 and .7 (None were lower than .6).

![](https://raw.githubusercontent.com/SummerBigData/MattRepo/master/LeafClassification/images/CosineSimilarities-2.jpg)

Afterwards, I set up the CNN to see how well it would do. Images of size (50, 50) with a very basic CNN runs significantly slower than my SoftMax classifier and the rate of decreasing val_loss is much slower. I set up the model so that first the images would be convolved and pooled, flattened, ran through one dense hidden layer and attached to the pre-extracted features. These features were then ran through the network that was structured just like my origin al neural network. The over-all structure of my CNN will be shown later. After multiple trail and errors I was unable to beat my lowest score from the softmax classifier neural network. I tried increasing the image size to (100, 100), but received worse results so I reverted back to (50, 50) and tried to come up with a new idea. One of the top competitors in this competition discussed how he used the original images to gain more features that could be used to train our models. Following his advice I ended up using the images
* Height
* Width
* Aspect ratio
* If they were horizontal or not
* Square
* Average pixel value

I attached these features onto the pre-extracted features and ran my CNN with them to see if I could receive better results. After tweaking the amount of hidden layers and their sizes I was able to obtain a Kaggle score of 0.01763. This placed me around 180 on the public leader board. Unsure of what to do next I looked into using the variational auto-encoder (VAE) to see if there were any characteristics of the images that I was not taking into account. I set up a neural network to run on:

`# VAE model = encoder + decoder`
`# build encoder model`
`inputs = Input(shape=input_shape, name='encoder_input')`
`x = Dense(512, activation='relu')(inputs)`
`x = Dropout(0.2)(x)`
`x = Dense(320, activation = "relu")(x)`
`x = Dropout(0.2)(x)`
`x = Dense(240, activation = "relu")(x)`
`x = Dropout(0.2)(x)`
`x = Dense(192, activation = "relu")(x)`
`z_mean = Dense(latent_dim, name='z_mean')(x)`
`z_log_var = Dense(latent_dim, name='z_log_var')(x)`

# use reparameterization trick to push the sampling out as input
# note that "output_shape" isn't necessary with the TensorFlow backend
z = Lambda(sampling, output_shape=(latent_dim,), name='z')([z_mean, z_log_var])

# instantiate encoder model
encoder = Model(inputs, [z_mean, z_log_var, z], name='encoder')
encoder.summary()
plot_model(encoder, to_file='VAE/vae_mlp_encoder.png', show_shapes=True)

# build decoder model
latent_inputs = Input(shape=(latent_dim,), name='z_sampling')
x = Dense(192, activation = "relu")(latent_inputs)
x = Dropout(0.2)(x)
x = Dense(240, activation = "relu")(x)
x = Dropout(0.2)(x)
x = Dense(320, activation = "relu")(x)
x = Dropout(0.2)(x)
x = Dense(512, activation='relu')(x)
outputs = Dense(original_dim, activation='sigmoid')(x)`