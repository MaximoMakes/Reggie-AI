"""Bounded reusable batch store. Falls back to dynamic packing on large user lessons."""
import torch
import reader
def bytes_needed(rows):
    n=max(len(r['ids']) for r in rows);s=max(len(r['prev']) for r in rows)
    return len(rows)*(n*(16+4*(14+reader.SIZE))+s*(8+n+reader.G))
class Batches:
    def __init__(self,rows,device,cap=192*1024**2):
        self.rows=rows;self.device=device
        size=bytes_needed(rows)
        self.store=None
        if size<=cap and (str(device)=='cpu' or torch.cuda.mem_get_info(device)[0]>size+512*1024**2):
            self.store=reader.pack(rows,device)
        self.cache_bytes=size if self.store is not None else 0
    def select(self,ids):
        if self.store is None:return reader.pack([self.rows[j] for j in ids],self.device)
        idx=torch.as_tensor(ids,dtype=torch.long,device=self.device)
        return tuple(t.index_select(0,idx) for t in self.store)
