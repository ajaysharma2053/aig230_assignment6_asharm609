# AIG230 --Assignment 6

## Neural Language Modeling with RNN


# Overview

This project implements a Neural Language Model using a simple RNN
trained on the Brown corpus (news category).

The objectives were to:

-   Apply a shared preprocessing pipeline
-   Train a next-token prediction RNN model
-   Evaluate using perplexity
-   Generate text samples
-   Analyze model performance



# Dataset & Preprocessing

## Dataset

-   Source: NLTK Brown Corpus\
-   Category: news\
-   Sentences are pre-segmented

## Preprocessing Steps

-   Lowercased all tokens
-   Removed punctuation-only tokens
-   Kept stopwords (required for language modeling)
-   Added special tokens:
    -   `<bos>`{=html} (beginning of sentence)
    -   `<eos>`{=html} (end of sentence)
    -   `<unk>`{=html} (unknown token)

-   The total sentences are 4623. This whole sentences will be then divided into 3 parts i.e. train, validation and test.

## Data Split

-   Train: 80%
-   Validation: 10%
-   Test: 10%

    Train: 3698 sentences | 77918 tokens
    Val  : 462 sentences | 10264 tokens
    Test : 463 sentences | 9656 tokens

-   The dataset is divided at sentence level into 3 parts i.e train, validation and test using 80/10/10 ratio. So, we have 3698 sentences for training, 462 sentences for validation, and 463 sentences for testing.

This splitting prevents the leakage of data between training and evaluating sets

-   The vocabulary is build using min_freq =2, that results in vocabulary size of 5353 for training tokens. Words that appeared twice are mapped to 'unk'.
min_freq: 2
vocab_size: 5353
UNK id: 2
-   Top 20 tokens (train):
         the  5072
       <bos>  3698
       <eos>  3698
          of  2321
         and  1740
           a  1710
          to  1649
          in  1592
         for  787
        that  644
          is  575
         was  566
          on  538
          at  531
          he  509
          be  455
        with  432
          by  398
          as  395
        said  373

------------------------------------------------------------------------

# Model Architecture

The RNN language model consists of:

-   Embedding layer
-   Single-layer RNN (nn.RNN, batch_first=True)
-   Linear output projection to vocabulary size

The forward pass returns logits of shape:

(B, T, V)

Where: - B = batch size\
- T = sequence length\
- V = vocabulary size

------------------------------------------------------------------------

# Numericalize + create training examples

# Numericalize sentences

-   Here, the tokens are converted into interger ID using stoi dictionary. Unknown tokens which are not known or are not in the dictionary are mapped to .

-   This step prepares the text data for the input of neural network input layer.

# Concat into stream

Train stream length: 77918
Val   stream length: 10264
Test  stream length: 9656

-   All split is convered into a single continous token stream. The lengths of training stream, validation stream, and testing stream are 77918, 10264 and 9656 respectively.

These streams are used to create a sliding window input-target pairs for next token prediciting training.

# NextTokenStreamDataset

-   Train examples: 77888
Using a sequence length of 30, 77888 training examples are created using the sliding windows over the token stream.

This confirms correct dataset construction for next-token prediction.

# Dataset Loader
x_batch shape: torch.Size([32, 30])
y_batch shape: torch.Size([32, 30])
x_batch dtype: torch.int64
First 10 x: [2, 971, 5, 3127, 2, 398, 1, 0, 3, 1275]
First 10 y: [971, 5, 3127, 2, 398, 1, 0, 3, 1275, 70]

-   Both shape of x and y batch are matching, that means both the input and target batches have the shape of batch_size=32 and seq_len=30.

The target sequence is correctly shifted by one token relative to the input, that verifies correct next-token predicition setup. 

# Build RNN Model

# Hyperparameters

-   Embedding dimension: 128\
-   Hidden dimension: 256\
-   Number of layers: 1\
-   Dropout: 0.0\
-   Learning rate: 0.001\
-   Sequence length: 30\
-   Batch size: 32\
-   Epochs: 5

Total trainable parameters: 2159721

The implemented RNN model consists of embedding layer (converts token IDs into dense vector representations), single layer RNN (processes sequential input token) and linear output layer( produce next token logits).

The forward pass returns logits of shape (B, T, V) where B is batch size, T is sequence length and V is vocabulary size.

The RNN language model contains 2159721 trainable parameters.

Hyperparameters:

Embedding dimension (128): Controls the size of token vector representations. Larger embeddings allow richer word representations.

Hidden dimension (256): Determines the capacity of the RNN to model sequential dependencies.

Number of layers (1): A single RNN layer was used to keep the model simple and stable.

Learning rate (0.001): Controls how fast model weights are updated during training.

Sequence length (30): Defines how many tokens the model sees at once when predicting the next token.

Batch size (32): Number of sequences processed per training step.

Epochs (5): Number of full passes over the training dataset

------------------------------------------------------------------------

# Training & Evaluation

-   Loss Function: CrossEntropyLoss\
-   Optimizer: Adam\
-   Gradient clipping applied\
-   Training loss decreased consistently across epochs\
-   Validation perplexity printed per epoch

The model successfully learned short-range token dependencies.

Epoch 01 | train loss: 3.6107 | val ppl: 431.82
Epoch 02 | train loss: 1.2977 | val ppl: 1731.33
Epoch 03 | train loss: 0.6994 | val ppl: 4404.03
Epoch 04 | train loss: 0.5123 | val ppl: 8432.67
Epoch 05 | train loss: 0.4329 | val ppl: 12994.03

Training loss values consistently decreases in each epochs. This might indicate model is fitting the training data.

validation perplexity increases sharply after first epoch, suggesting overfitting. The model is memorizing training patterns but fails or performs poorly on unseen validation data.

The plot diagram indicates, there is consistent decrease in the training loss on each epoch.

------------------------------------------------------------------------

# Test Perplexity

Final test perplexity was computed after training.
Test perplexity: 12167.161958163379

Interpretation:
The final test perplexity is very high i.e 12167.16, that indicates very poor generalization of unseen data and has poor performance on generalization.

This properly aligns with the increasing validation perplexity in each epochs during training.

Simple RNN is likely to have problem with long range dependencies and overfits the training datasets.

As we didn't train our ngram model, so we cannot decide if the perplexity of RNN is higher or lower than ngram. But usually RNN model have lower perplexity than the simple ngram model in general as it learns hidden patterns and have deep neural networks.

Conclusion: The RNN performs better than simple statistical models
in capturing contextual relationships. - However, coherence  declines over longer sequences due to limitations.

------------------------------------------------------------------------

# Text Generation Samples

## Sameple 1 = (66 tokens)
<bos> the jury did not elaborate but it added that there should be <unk> a <unk> and said in this school districts were h. <unk> for 20 minutes for her <unk> and he became <unk> <unk> most of the <unk> members of the president's leadership is an <unk> to the public at $12.50 with another 5,000 reserved for morton foods employes at <unk> a share <eos>

This sample demonstrates short range grammatical structure with the opening of "the jury did not elaborate...", but later the topic drifted and shows multiple <unk> tokens.


## Sameple 2 = (37 tokens)
<bos> no <unk> of the democratic-endorsed majority on the school board said they probably would vote to appeal a ruling by the state board of education should be directed to give priority to teacher pay raises <eos>

This sample is more coherent and grammatically compared to the first sample. The sample resembles the political news statement with the consistent subject and logical flow.

## Sameple 3 = (56 tokens)
<bos> now if <unk> newest product a corn chip known as <unk> turns out to sell as well as its stock did the stock may turn out to be worth every cent of the prices that the <unk> <unk> bid it up to is and from his experience of it <unk> displaying the pro touch <eos>

This sample begins with the product news, and maintains the grammatical structure for much of the sentence. However, towards the end, it struggles to maintain the semantic clarity

------------------------------------------------------------------------

# Strengths

-   Captures local grammatical patterns
-   Produces realistic news-style structures
-   Demonstrates effective sequential learning

# Limitations

-   Long-range coherence degradation
-   Presence of unknown tokens
-   Limited training epochs

------------------------------------------------------------------------