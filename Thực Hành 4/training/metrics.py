from data_utils.vocab import tokenize


def rouge_l(reference, prediction):
    reference = [word for word in tokenize(reference) if word.isalnum()]
    prediction = [word for word in tokenize(prediction) if word.isalnum()]
    if not reference or not prediction:
        return 0.0
    previous = [0] * (len(prediction) + 1)
    for word in reference:
        current = [0]
        for index, token in enumerate(prediction, 1):
            match = previous[index - 1] + 1 if word == token else max(current[-1], previous[index])
            current.append(match)
        previous = current
    return 2 * previous[-1] / (len(reference) + len(prediction))
