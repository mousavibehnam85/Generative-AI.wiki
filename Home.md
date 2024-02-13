Welcome to the Generative-AI wiki!

# In this work AI starts improvising data and photos with noise as input
# MNIST for Generative AI

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Reshape, Flatten
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.optimizers import Adam

# Load and preprocess the MNIST dataset
(X_train, _), (_, _) = mnist.load_data()
X_train = X_train / 255.0  # Normalize pixel values between 0 and 1
X_train = X_train.reshape(X_train.shape[0], 28, 28, 1)

#Define the generator model
def build_generator(latent_dim):
    generator = Sequential()
    generator.add(Dense(128, input_dim=latent_dim))
    generator.add(LeakyReLU(alpha=0.01))
    generator.add(Dense(784, activation='sigmoid'))
    generator.add(Reshape((28, 28, 1)))
    return generator

#Define the discriminator model
def build_discriminator():
    discriminator = Sequential()
    discriminator.add(Flatten(input_shape=(28, 28, 1)))
    discriminator.add(Dense(128))
    discriminator.add(LeakyReLU(alpha=0.01))
    discriminator.add(Dense(1, activation='sigmoid'))
    return discriminator

# Compile the discriminator model
discriminator = build_discriminator()
discriminator.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.0002, beta_1=0.5), metrics=['accuracy'])

#Compile the combined GAN model
latent_dim = 100
generator = build_generator(latent_dim)
discriminator.trainable = False
gan = Sequential([generator, discriminator])
gan.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.0002, beta_1=0.5))

# Define a function to train the GAN
def train_gan(X_train, latent_dim, epochs=100, batch_size=128):
    for epoch in range(epochs):
        # Train discriminator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_images = generator.predict(noise)
        real_images = X_train[np.random.randint(0, X_train.shape[0], batch_size)]
        X = np.concatenate([real_images, fake_images])
        y_dis = np.zeros(2 * batch_size)
        y_dis[:batch_size] = 0.9  # Label smoothing
        discriminator.trainable = True
        d_loss = discriminator.train_on_batch(X, y_dis)
        
        # Train generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        y_gen = np.ones(batch_size)
        discriminator.trainable = False
        g_loss = gan.train_on_batch(noise, y_gen)
        
        # Print progress
        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Discriminator Loss: {d_loss[0]}, Generator Loss: {g_loss}')
            save_generated_images(epoch, generator)

#Define a function to save generated images
def save_generated_images(epoch, generator, examples=100, dim=(10, 10), figsize=(10, 10)):
    noise = np.random.normal(0, 1, (examples, latent_dim))
    generated_images = generator.predict(noise)
    generated_images = generated_images.reshape(examples, 28, 28)

    plt.figure(figsize=figsize)
    for i in range(examples):
        plt.subplot(dim[0], dim[1], i+1)
        plt.imshow(generated_images[i], interpolation='nearest', cmap='gray')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'gan_generated_image_epoch_{epoch}.png')
    plt.close()

#Train the GAN
train_gan(X_train, latent_dim, epochs=10000, batch_size=128)



import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize,rescale

# Generate new images
def generate_images(generator, latent_dim, num_images):
    noise = np.random.normal(0, 1, (num_images, latent_dim))
    generated_images = generator.predict(noise)
    generated_images = generated_images.reshape(num_images, 28, 28)  # Adjusted for CIFAR-100
    return generated_images

# Example: Generate 10 new images
new_images = generate_images(generator, latent_dim, 10)

#Resize the images using bicubic interpolation

resized_images = np.zeros((len(new_images), 28,28))
for i, image in enumerate(new_images):
    resized_images[i] = resize(image, (28,28), mode='constant', order=3)

# Plot the resized images
plt.figure(figsize=(10, 10))
for i in range(len(resized_images)):
    plt.subplot(1, len(resized_images), i+1)
    plt.imshow(resized_images[i], cmap='gray')
    plt.title(f'{i+1}')
    plt.axis('off')
plt.show()

<img width="849" alt="Screenshot 2024-02-13 at 2 11 44 PM" src="https://github.com/mousavibehnam85/Generative-AI/assets/154640858/ca76330f-8614-4400-9bd4-772d89a4af6e">


# Discriminate images
def discriminate_images(discriminator, images):

    # Reshape images for the discriminator
    images = images.reshape(-1, 28, 28, 1)
    # Predict the probability of each image being real (1) or fake (0)
    predictions = discriminator.predict(images)
    return predictions

#Example: Discriminate the new images
predictions = discriminate_images(discriminator, new_images)
print(predictions)

<img width="852" alt="Screenshot 2024-02-13 at 2 12 28 PM" src="https://github.com/mousavibehnam85/Generative-AI/assets/154640858/b1277f8d-53d6-430a-b95e-afdb6b9fb7c2">


# We do training for CIFAR100 but we choose few classes since training length is an issue

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar100
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Reshape, Flatten
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.optimizers import Adam

# Load and preprocess the CIFAR-100 dataset with 1 or 2 classes
(train_images, train_labels), (_, _) = cifar100.load_data()
train_images = train_images / 255.0  # Normalize pixel values between 0 and 1

# Filter dataset for classes 0 and 1
class_indices = [4,6,8]
selected_indices = [i for i, label in enumerate(train_labels) if label[0] in class_indices]
train_images = train_images[selected_indices]
train_labels = train_labels[selected_indices]


#Define the generator model
def build_generator(latent_dim):
    generator = Sequential()
    generator.add(Dense(128, input_dim=latent_dim))
    generator.add(LeakyReLU(alpha=0.01))
    generator.add(Dense(3072, activation='sigmoid'))
    generator.add(Reshape((32, 32, 3)))
    return generator

#Define the discriminator model
def build_discriminator():
    discriminator = Sequential()
    discriminator.add(Flatten(input_shape=(32, 32, 3)))
    discriminator.add(Dense(128))
    discriminator.add(LeakyReLU(alpha=0.01))
    discriminator.add(Dense(1, activation='sigmoid'))
    return discriminator

#Compile the discriminator model
discriminator = build_discriminator()
discriminator.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.0002, beta_1=0.5), metrics=['accuracy'])

#Compile the combined GAN model
latent_dim = 100
generator = build_generator(latent_dim)
discriminator.trainable = False
gan = Sequential([generator, discriminator])
gan.compile(loss='binary_crossentropy', optimizer=Adam(lr=0.0002, beta_1=0.5))

# Define a function to train the GAN
def train_gan(train_images, latent_dim, epochs=500, batch_size=128):
    for epoch in range(epochs):
        # Train discriminator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_images = generator.predict(noise)
        real_images = train_images[np.random.randint(0, train_images.shape[0], batch_size)]
        X = np.concatenate([real_images, fake_images])
        y_dis = np.zeros(2 * batch_size)
        y_dis[:batch_size] = 0.9  # Label smoothing
        discriminator.trainable = True
        d_loss = discriminator.train_on_batch(X, y_dis)
        
        # Train generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        y_gen = np.ones(batch_size)
        discriminator.trainable = False
        g_loss = gan.train_on_batch(noise, y_gen)

        # Calculate precision
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        generated_images = generator.predict(noise)
        real_pred = discriminator.predict(real_images).ravel()
        fake_pred = discriminator.predict(generated_images).ravel()
        precision = 0.5 * (np.mean(real_pred > 0.5) + np.mean(fake_pred < 0.5))

        

        #Check if precision meets desired threshold
        if precision >= 0.999:
            print(f'Reached desired precision desired at epoch {epoch}')
            break

#Train the GAN
train_gan(train_images, latent_dim, epochs=2000, batch_size=128)






# Generate new images
def generate_images(generator, latent_dim, num_images):
    noise = np.random.normal(0, 1, (num_images, latent_dim))
    generated_images = generator.predict(noise)
    generated_images = generated_images.reshape(num_images, 32, 32, 3)  # Adjusted for CIFAR-100
    return generated_images


#Example: Generate 10 new images
new_images = generate_images(generator, latent_dim, 10)

# Print new images and their discriminator predictions
for i in range(len(new_images)):
    plt.imshow(new_images[i])
    plt.title(f'Generated Image {i+1}')
    plt.axis('off')
    plt.show()
<img width="573" alt="Screenshot 2024-02-13 at 2 16 56 PM" src="https://github.com/mousavibehnam85/Generative-AI/assets/154640858/59473b30-337d-4fcf-8c10-73dc1e5b1eaa">




# Discriminate images
def discriminate_images(discriminator, images):
    # Reshape images for the discriminator
    images = images.reshape(-1, 32, 32, 3)  # Adjusted for CIFAR-100
    # Predict the probability of each image being real (1) or fake (0)
    predictions = discriminator.predict(images)
    return predictions

#Example: Discriminate the new images
predictions = discriminate_images(discriminator, new_images)
print(predictions)

<img width="571" alt="Screenshot 2024-02-13 at 2 15 08 PM" src="https://github.com/mousavibehnam85/Generative-AI/assets/154640858/27345179-1955-4335-8a81-97d5a6de528f">
-AI/assets/154640858/865a9e19-bb07-448e-9630-7a4f350f5775">


