from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
dataset = pd.read_csv(r'C:\Users\HP\Desktop\sample\SICK.txt', sep='\t')
dataset.head()


train_data = dataset[dataset['SemEval_set'] == 'TRAIN']
test_data = dataset[dataset['SemEval_set'] == 'TEST']


filtered_data = train_data[train_data['relatedness_score'] >= 2.5]
 
sentences = pd.concat([filtered_data['sentence_A'], filtered_data['sentence_B']]).unique().tolist()

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(sentences, convert_to_tensor=False)
embeddings = np.array(embeddings)


def find_similar_sentences(new_sentence, sentences, embeddings, threshold=0.5):
    new_embedding = model.encode([new_sentence], convert_to_tensor=False)
    similarities = cosine_similarity(new_embedding, embeddings)[0]

    results = [(sentence, score) for sentence, score in zip(sentences, similarities) if score >= threshold]
    return results


new_sentence = input("Enter a sentence: ")
similar_sentences = find_similar_sentences(new_sentence, sentences, embeddings, threshold=0.5)
if len(similar_sentences) == 0:
    print("No statements found")
else:
    print("Similar sentences:")
    for sent, score in similar_sentences[:]:
        print(f"Score: {score:.3f} | Sentence: {sent}")
