import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
import pandas as pd


COLORS = ['#FFB3B3', '#FFD9B3', '#FFFAB3', '#B3FFB3', '#B3FFD9',
        '#B3FAFF', '#B3D1FF', '#D1B3FF', '#FFB3F0', '#FFB3C6']

def plot_images(imgs, class_names, labels = None, indices = None, n_cols = 5, title = None, image_size = (2.0,2.2), predicted_labels = None):
    """
    Plots a random number of images from the dataset
    """

    images = np.array(imgs)
    n_images = len(images)
    n_rows = int(np.ceil(n_images / n_cols))

    fig_width = n_cols * image_size[0]
    fig_height = n_rows * image_size[1]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height)) 
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        ax = axes[i]
        if i < n_images:
            #Plot the images whose indices are in the list of indice of the dataset - 28x28 pixels
            img = images[i].reshape(28, 28)
            #Interpolation to avoid the pixelated effect of the images 
            ax.imshow(img, cmap='gray_r', interpolation = 'nearest')
            ax.axis('off')

            if labels is not None:
                label = int(labels[i])
                suptitle = class_names.get(label, str(label))
                if indices is not None:
                    suptitle = f'Img = [{indices[i]}] {suptitle}'
                    

                if predicted_labels is not None:
                    predicted_label = int(predicted_labels[i])
                    prediction_name = class_names.get(predicted_label, str(predicted_label))
                    color = "#83F96B" if predicted_label == label else "#EF4D4D"
                    ax.set_title(f'Real label -> {suptitle}\nPredicted label -> {prediction_name}', fontsize=10, color=color)
                else:
                    ax.set_title(suptitle, fontsize=10, style = 'italic')
        else:
            ax.axis('off')

    if title is not None:
        plt.suptitle(title, fontsize = 14, fontweight = 'bold', y = 1.02)

    plt.tight_layout()
    plt.show()    
    return fig

def plot_class_distribution(y,classes):
    unique_classes, counts = np.unique(y, return_counts=True)
    class_labels = [classes[c] for c in unique_classes]

    fig,ax = plt.subplots(figsize=(10,6))
    bars = ax.bar(class_labels, counts, color = COLORS, edgecolor = 'white', linewidth=0.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count), ha = 'center', va = 'bottom', fontsize = 10)

    ax.set_xlabel('Class', fontsize = 11)
    ax.set_ylabel('Number of samples', fontsize = 11)
    ax.set_title('Distribution of classes in the dataset', fontsize = 14, fontweight = 'bold')
    ax.set_ylim(0, counts.max() * 1.1)
    plt.xticks(rotation = 30, ha = 'right', fontsize = 9)
    
    plt.tight_layout()
    plt.show()

    n = len(y)
    print(f'--- Class distribution ---')
    df = pd.DataFrame({'Class': [classes[c] for c in unique_classes], 'Count': counts, 'Percentage': [f'{(count/n)*100:.2f}%' for count in counts]})
    display(df)

def plot_mean_std_by_class(X, y, classes):
    unique_clases = np.unique(y)

    fig,axes = plt.subplots(2,len(unique_clases), figsize=(len(unique_clases)* 2.8, 6))

    for i, class_ in enumerate(unique_clases):
        images_in_class = X[y == class_]
        mean_image = np.mean(images_in_class, axis=0).reshape(28, 28)
        std_image = np.std(images_in_class, axis=0).reshape(28, 28)
        
        axes[0,i].imshow(mean_image, cmap='gray_r', interpolation = 'nearest', aspect = 'auto')
        axes[0,i].set_title(classes[class_], fontsize = 10, fontweight = 'bold')
        axes[0,i].axis('off')
        
        axes[1,i].imshow(std_image, cmap='hot', interpolation = 'nearest', aspect = 'auto')
        axes[1,i].axis('off')
    
    axes[0,0].set_ylabel('Mean', fontsize = 10, fontweight = 'bold', va = 'center', rotation = 0)
    axes[1,0].set_ylabel('Standard Deviation', fontsize = 10, fontweight = 'bold', va = 'center', rotation = 0)    
    fig.suptitle('Mean and standard deviation values per class', fontsize = 14, fontweight = 'bold', y = 1.02)

    plt.tight_layout()
    plt.show()

def split_verify(splits,classes):
    y_train = splits['y_train']
    y_test = splits['y_test']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, y_subset, subset in [(axes[0], y_train, 'Train'), (axes[1], y_test, 'Test')]:
        unique, counts = np.unique(y_subset, return_counts = True)
        class_names = [classes[c_index] for c_index in unique]
        bars = ax.bar(class_names, counts, color = COLORS, edgecolor = 'white')

        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20, str(count), ha = 'center', va = 'bottom', fontsize = 7)
        
        ax.set_title(f'{subset} set (N = {len(y_subset)}:, )', fontsize = 11, fontweight = 'bold')
        ax.set_ylabel('Count')
        ax.set_ylim(0,counts.max() * 1.2)
        plt.setp(ax.get_xticklabels(), rotation = 35, ha = 'right', fontweight = 'bold')

    fig.suptitle('Stratified split verification 80/20', fontsize = 14)
    
    plt.tight_layout()
    plt.show()

def plot_components(variances, n_components):
    _, ax = plt.subplots(figsize = (10,5))
    
    ax.plot(range(1, len(variances) + 1), variances * 100, color = '#FFB3B3', linewidth = 2)
    ax.axhline(y = 90, color = 'red', linestyle = '--', linewidth = 1.5, label = '90% threshold')
    ax.axvline(x = n_components, color = '#B3FFD9', linestyle = '--', linewidth = 1.5, label = f'{n_components}components')
    ax.scatter(n_components, 90, color = 'white', zorder = 5)
    ax.set_xlabel('Number of components', fontsize = 11)
    ax.set_ylabel('Cumulative explained variance (%)', fontsize = 11)
    ax.set_title('Cumulative explained variance vs. number of used components')
    ax.legend(fontsize = 10)
    
    plt.tight_layout()
    plt.show()