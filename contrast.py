"""Extra training examples for the proposal gate. Never use evaluation text."""
import itertools


def supplemental():
    # Aligned contrasts. When parallel noun phrases are coordinated, both must stay.
    phrases = [
        ("O lápis", "o pincel", "sumiu na aula", "ficaram na sala"),
        ("A rua", "o beco", "foi interditado", "ficaram sem luz"),
        ("O violino", "a viola", "desafinou de novo", "chegaram juntos"),
        ("The kettle", "the pitcher", "is on the counter", "are on the counter"),
        ("The glacier", "the hill", "was visible", "were visible"),
        ("The bag", "the satchel", "has a torn strap", "have torn straps"),
    ]
    for first, second, singular, plural in phrases:
        clean=second.capitalize()+" "+singular+"."
        yield first+", "+second+" "+singular+".",clean
        for extra in ["", " e o resto", " and the others"]:
            if extra and ("and" in extra)!=(first.startswith("The")):
                continue
            both=first+", "+second+extra+" "+plural+"."
            yield both,both
    for cue,first,second in itertools.product(["Antes disso","Primeiro"],["Prepare a tinta","Cubra a massa"],["pegue a luva","ponha o avental"]):
        yield first+". "+cue+", "+second+".",second.capitalize()+". "+first+"."
    for cue,first,second in itertools.product(["Before that","First"],["Check the microphone","Plug in the cable"],["mute the speakers","turn down the volume"]):
        yield first+". "+cue+", "+second+".",second.capitalize()+". "+first+"."
    for keep in ["Um, dois, três.", "É, pode ser.", "É, Não e Talvez são opções.",
                 "Um, Dois e Três são títulos.", "Um, eu escolho um.",
                 "Wait, wait, slow down.", "Hi, Pat, nice to see you.",
                 "Tem, sim, muito tempo.", "Ele, não, ela chegou.", "Eu prometo, eu tento."]:
        yield keep,keep
    for count, cue, noun in itertools.product(["4","6"],["wait","sorry","I mean","actually"],["trucks","seats"]):
        yield f"Book {count}, {cue}, 9 {noun}.",f"Book 9 {noun}."
    for first, second in [("I might","I will"),("I guess","I think"),("Eu devia","eu posso")]:
        source=first+", "+second+"..."
        yield source,source
