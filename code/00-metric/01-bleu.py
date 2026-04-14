from nltk.translate.bleu_score import sentence_bleu

candidate = ['this','is','a','new','car']
reference = [['this','is','a','new','book'],['this','is','a','old','book']]

print(sentence_bleu(references=reference, hypothesis=candidate, weights=(1, 0, 0, 0)))
print(sentence_bleu(references=reference, hypothesis=candidate, weights=(0.5, 0.5, 0, 0)))
print(sentence_bleu(references=reference, hypothesis=candidate, weights=(0.33, 0.33, 0.33, 0)))
print(sentence_bleu(references=reference, hypothesis=candidate, weights=(0.25, 0.25, 0.25, 0.25)))