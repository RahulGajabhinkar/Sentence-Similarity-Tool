Data Collection: 
	Data is collected from the existing dataset in the huggingface database 	platform and imported it in to the program using pandas(python library) 

Data Cleaning: 
	Since the requirement is the relatedness_score greater than  or equal to 2.5 removing the sentences with lessthan 2.5 threshold between sentence A and sentence B  
        Instead of checking both the sentences (A and B) because they are almost similar, Concatinating them into one makes easy computing.

Model Selection: 
	Selecting the pretrained 'all-MiniLm-L6-v2' model since it works on processing NLP and converts each sentence into a vector
       processing those sentences as embeddings which is generally a vector

Calculating Threshold value: 
      We process the new input sentence using model and find the similarity between the existing data and outputting the results whose threshold values are greater than or equal to 2.5 stored in results


