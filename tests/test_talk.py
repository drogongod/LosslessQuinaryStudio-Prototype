# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Does a long talk stay together? Runs the chat program itself. test_talk.py CONVERTED_CHAT_MODEL [--card] [--short] [--long]
--short: a few messages. Otherwise past 2,048 word-pieces. --long: past the full 8,192 (minutes), where the middle is let go."""
import _here
import sys,json,subprocess,time,egypt_model as E
a=sys.argv; F=a[1]; G=[x['a'][:2600] for x in json.load(open(E.HERE+'/learning_chats.json',encoding='utf-8'))[-30:]]; R='Read this and reply only OK: '
n=0 if '--short' in a else 14 if '--long' in a else 5
Q=['My name is Sam and my dog is called Biscuit. Just say hello.','x '*9000,'Pick a color and tell me only its name.']+[R+x for x in G[:n]]+['What is my dog called? A few words.','And what is my name?']
p=subprocess.Popen([sys.executable,'-u',E.HERE+'/egypt_chat.py',F,'--pipe']+['--card']*('--card' in a),stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8'); i=0; c=''; A=[]; notes=[]; T=[]; t=time.time()
for l in p.stdout:
    try: k,v=next(iter(json.loads(l).items()))
    except ValueError: continue
    if k=='text': c+=v; continue
    if k=='note': notes.append((i,v)); continue
    if k=='ready': print(v)
    else: A.append(c.strip()); T.append(round(time.time()-t,1))
    c=''
    if i==len(Q): break
    t=time.time(); p.stdin.write(json.dumps(dict(say=Q[i]))+'\n'); p.stdin.flush(); i+=1
p.stdin.close(); p.wait(30); bad=0
def ok(n,x,note=''):
    global bad; bad+=not x; print('PASS' if x else 'FAIL',n,note)
print('answers:',[x[:70] for x in A if x!='OK']); print('seconds for each message:',T)
ok('a message that is too long is refused and the talk goes on',A[1]=='' and 'too long' in notes[0][1])
ok('remembers the dog',  'biscuit' in A[-2].lower()); ok('remembers the name','sam' in A[-1].lower())
ok('says so when it lets go of the middle' if n==14 else 'nothing let go',any('let go' in x for _,x in notes)==(n==14)); print('RESULT',bad or 'ok'); sys.exit(bad>0)
