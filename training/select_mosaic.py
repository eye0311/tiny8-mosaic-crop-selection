"""Select-Mosaic adaptation (arXiv:2406.05412), four-way density/slot ranking."""
import random


def arrange(patches, x, y, size):
    area = (x*y, (2*size-x)*y, x*(2*size-y), (2*size-x)*(2*size-y))
    density = [len(p["cls"])/(p["img"].shape[0]*p["img"].shape[1]) for p in patches]
    order = [None]*4
    for slot, src in zip(sorted(range(4),key=area.__getitem__,reverse=True),
                         sorted(range(4),key=density.__getitem__,reverse=True)):
        order[slot] = src
    return order, area, density


def apply():
    from ultralytics.data.augment import Mosaic
    original = Mosaic._mosaic4

    def selected(self, labels):
        # Peek without changing the stock RNG stream. The native assembler draws this centre.
        state = random.getstate()
        y, x = (int(random.uniform(-b, 2*self.imgsz+b)) for b in self.border)
        random.setstate(state)
        patches = [labels, *labels["mix_labels"]]
        order, _, _ = arrange(patches, x, y, self.imgsz)
        arranged = [patches[i].copy() for i in order]
        arranged[0]["mix_labels"] = arranged[1:]
        return original(self, arranged[0])

    Mosaic._mosaic4 = selected
