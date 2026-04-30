def calculate_atc_score(length,height,chest,rump):

    score = 0

    
    if length > 250:
        score += 3
    elif length > 180:
        score += 2
    else:
        score += 1


    if height > 250:
        score += 3
    elif height > 180:
        score += 2
    else:
        score += 1


    if chest > 100:
        score += 2
    else:
        score += 1



    if rump < 20:
        score += 2
    else:
        score += 1

    return score