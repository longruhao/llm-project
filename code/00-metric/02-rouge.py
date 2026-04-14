from rouge import Rouge

generater = 'This is good book'
reference = ['This is a great book','This is good book']

rouge =Rouge()
print(rouge.get_scores(generater, reference[1]))