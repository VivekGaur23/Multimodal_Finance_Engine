from transformers import AutoTokenizer , AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

class FinBERTSentimentAnalyzer:
    def __init__(self):
        # Model and Tokenizer Initialization
        self.model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        # Load pre-trained FinBERT model
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        # Set device as GPU if available, else CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Move model to the selected device
        self.model.to(self.device)
        # Put the model in evaluation mode
        self.model.eval()
        # Define sentiment labels (ProsusAI/finbert uses: 0=positive, 1=negative, 2=neutral)
        self.labels = ['positive', 'negative', 'neutral']

    def analyze_sentiment(self, text:str) -> dict:
        # Tokenize the input text
        inputs = self.tokenizer(
            text,
            return_tensors = "pt", # Pytorch tensors
            truncation = True, # Cut off long texts
            padding = True, # Pad short texts
            max_length = 512 # Max length FinBERT can handle
        )
        # Move inputs to the selected device
        inputs = {key: val.to(self.device) for key, val in inputs.items()} # Moves all map key,values to the available device like GPU or CPU
        
        # Run the model to get raw outputs
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Get logits from outputs:Logits are the raw, unnormalized scores outputted by the last layer of the model
        logits = outputs.logits
        # Apply softmax to convert logits to probabilities
        probabilities = F.softmax(logits, dim=1)
        # Get the predicted class
        predicted_class = torch.argmax(probabilities, dim=1).item()
        # Get Probability score for each class
        scores = probabilities[0].tolist()
        # Prepare the final result
        return{
            'sentiment':self.labels[predicted_class],
            'scores':{
                'positive': scores[0],
                'negative': scores[1],
                'neutral': scores[2]
            },
            'confidence': max(scores)
        }

    # We do batching in groups of 16 to optimize performance in the best way:
    def analyze_batch(self, texts: list, batch_size: int = 16) -> list:
        """Analyze sentiment for multiple texts in batches"""
        all_results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )

            # Move to device
            inputs = {key: val.to(self.device) for key, val in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)

            # Process results
            probabilities = F.softmax(outputs.logits, dim=1)

            for j, probs in enumerate(probabilities):
                scores = probs.tolist()
                predicted_class = torch.argmax(probs).item()

                all_results.append({
                    'sentiment': self.labels[predicted_class],
                    'scores': {
                        'positive': scores[0],
                        'negative': scores[1],
                        'neutral': scores[2]
                    },
                    'confidence': max(scores)
                })

        return all_results

if __name__ == "__main__":
    # Test the analyzer
    analyzer = FinBERTSentimentAnalyzer()

    # Test single text
    result = analyzer.analyze_sentiment(
        "Apple reports record earnings, stock surges 10%"
    )
    print(result)

    # Test batch
    texts = [
        "Market crashes on recession fears",
        "Apple recorded marginal movement in its latest quartely performaces",
        "No significant changes in trading"
    ]
    results = analyzer.analyze_batch(texts)
    for r in results:
        print(r)
