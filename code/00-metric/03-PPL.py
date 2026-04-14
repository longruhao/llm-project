import math

sentences = [['this', 'is', 'a', 'tree'], ['this', 'is', 'a', 'tree']]
unigram = {'this': 3 / 10, 'is': 1 / 10, 'a': 3 / 10, 'book': 1 / 10, 'tree': 4 / 10}

PPL = 0
for sentence in sentences:
    logs = 0
    for word in sentence:
        logs += math.log(unigram[word],2)
    temp = -logs/len(sentence)
    PPL += 2**temp
print(PPL / len(sentences))
