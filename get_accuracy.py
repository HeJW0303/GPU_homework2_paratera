import jieba
from rouge_score import rouge_scorer

def get_accuracy(predictions, ground_truths):
    try:
        diff = len(ground_truths) - len(predictions)
        if diff > 0:
            predictions.extend([""] * diff)

        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        
        scores = []
        for pred, ref in zip(predictions, ground_truths):

            pred_tokens = " ".join(jieba.lcut(pred))
            ref_tokens = " ".join(jieba.lcut(ref))
            
            if not pred_tokens.strip() or not ref_tokens.strip():
                scores.append(0.0)
                continue

            score = scorer.score(ref_tokens, pred_tokens)
            scores.append(score['rougeL'].fmeasure)
        
        return sum(scores) / len(scores) if scores else 0
        
    except Exception as e:
        print(f"Evaluation error: {e}")
        return 0
