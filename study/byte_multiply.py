from __future__ import annotations
"""Brainfuck worksheet recipe: multiplication of two unsigned bytes."""

def program():
    a,temp,acc,b,q,odd,was_even=range(7)
    out=[]
    pointer=0
    def pos(cell):
        nonlocal pointer
        delta=cell-pointer
        out.append('>'*delta if delta>=0 else '<'*(-delta))
        pointer=cell
    def emit(cell,ops):
        pos(cell)
        out.append(ops)
    def loop(cell,body):
        emit(cell,'[')
        body()
        emit(cell,']')
    def increment_quotient():
        emit(odd,'-')
        emit(was_even,'-')
        emit(q,'+')
    def mark_odd():
        emit(was_even,'-')
        emit(odd,'+')
    def count_multiplier_byte():
        emit(b,'-')
        emit(was_even,'+')
        loop(odd,increment_quotient)
        loop(was_even,mark_odd)
    def copy_into_acc():
        emit(a,'-')
        emit(acc,'+')
        emit(temp,'+')
    def move_back():
        emit(temp,'-')
        emit(a,'+')
    def add_odd_base():
        emit(odd,'-')
        loop(a,copy_into_acc)
        loop(temp,move_back)
    def double_into_temp():
        emit(a,'-')
        emit(temp,'++')
    def restore_multiplier():
        emit(q,'-')
        emit(b,'+')
    def round():
        # Invariant (modulo 256): acc + a*b is the original product.
        # Consume b to get q=floor(b/2) and odd=b mod 2, then add
        # a if odd, replace a by 2a, and replace b by q.
        loop(b,count_multiplier_byte)
        loop(odd,add_odd_base)
        loop(a,double_into_temp)
        loop(temp,move_back)
        loop(q,restore_multiplier)
    emit(a,',')
    emit(b,',')
    loop(b,round)
    emit(acc,'.')
    return ''.join(out)
