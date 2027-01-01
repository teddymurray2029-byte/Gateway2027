"""Disjoint authored intent examples. No tools are executed."""
import random
import re

LABELS = ("A","B","C","D")
NAMES = ("calculator","calendar","code search","personal notes")
TRAIN = [
"multiply 19 by 11|calculate 40 percent of 95|subtract nine from fifty|compute the average of 4 and 9|divide 67 by 5|sum 21 and 31|what is 17 plus 14|find the square root of 225",
"schedule a meeting on Thursday|move my appointment to noon|book lunch tomorrow|set a reminder for Friday|cancel my next meeting|add a calendar event|when is my next appointment|show my schedule today",
"find a function in the repository|search code for the parser|locate class User in source|show the implementation of fetch|where is the login function defined|list callers of validate|find the file defining Router|search the project for parse_json",
"read my journal entry from April|find my notes on trees|search personal notes for rent|retrieve my saved grocery list|open the memo on coffee|what did I write about school|look up my diary from last week|show my saved notes about art"]
# Each row belongs to one evaluation round. Never used to generate training data.
TEST = [
["add 76 to 245|compute 10 divided by 2|what is 7 times 19|calculate the tip on $82 at 15 percent|average these values 5 6 7|evaluate 3 squared|total the prices 12 and 44|divide 144 into 12 parts|how much is 17 minus 3|multiply 48 and 12|convert one half to percent|sum the figures 12 7 and 1",
"schedule a dentist visit|push lunch back an hour|book a team call|what meetings are tomorrow|reserve Tuesday at three|delete the 4 pm event|set an alarm for my appointment|when is the birthday party scheduled|cancel our call on Wednesday|shift my next meeting later|show calendar for June|find a free hour tomorrow",
"where is class Cache declared|find references to run.py in the repo|search source for timeout|locate the Rust scheduler function|which module defines Controller|show implementations of Engine|list callers of send_mail|look up load in the codebase|trace imports of gateway|locate a symbol named Delta|find tests for parse in our project|show the auth handler source",
"pull up my gardening memo|what did I write about Paris|read my music journal|find personal notes from the trip|show my packing checklist|look in my diary for Emma|retrieve my saved story|open my notes from biology|search my notebook for invoices|show saved gift ideas|look up my last journal entry|find the recipe I wrote down"],
["compute a 20 percent discount on 71|multiply seven by nine|square the number 24|divide a hundred by four|add up 93 and 18|calculate half of 55|what is 78 plus 22|subtract 3 from 17|find the median of 2 8 9|evaluate 3 cubed|average 67 and 91|sum all integers from 1 to 10",
"book a haircut next month|remove my Friday meeting|put dinner on the calendar|check my availability Sunday|change the appointment to 9 am|set a reminder to call home|what events are on Monday|reschedule the sync to Friday|schedule a walk at noon|make room for a 2 pm meeting|cancel my doctor visit|when am I free tomorrow",
"locate the build script in our repo|search our source for TODO|show me the module exporting Client|which function calls parse_data|find the C code for dispatch|where do we define Metrics|find usages of init_gpu|open the source for model_load|search repository for index.ts|list references to class Data|find the config reader in code|show the definition of run_task",
"find my notebook entry on buses|show the poem I saved|open the journal page about dogs|retrieve the memo I wrote yesterday|look up my notes on geography|search my diary for my birthday|what did I jot down at lunch|read my shopping checklist|pull up my saved guitar lesson|find my travel journal|show personal notes on weather|look up the pizza recipe I saved"],
["calculate a quarter of 84|divide 30 by 7|sum the amounts 11 45 and 18|multiply two dozen by four|compute 5 factorial|add 61 and 47|subtract 100 from 305|evaluate the cube root of 27|what is 13 times 16|find the mean of 1 and 5|square 45|convert 0.4 to percent",
"schedule a workshop this week|move my next event to May|book an appointment with Sam|set a reminder at dawn|find my next open time slot|cancel the evening class on my calendar|postpone our team meeting|show the events for August|what is scheduled at 5 pm|reserve an hour for reading|delete the noon meeting|check my schedule for conflicts",
"locate all references to buffer_size in code|show where Session is defined|find the implementation of render|search project files for CUDA|find callers of tokenize|look for the parser in our repo|show the source of the reader|list classes in server.py|locate the function handling requests|which module imports torch|find the Gateway entry point in source|show usages of save_state",
"open my saved packing list|retrieve notes on family history|read my diary entry for March|look up the memo on insurance|what did I write about Denver|search my journal for birds|show my personal notes on math|find my saved dinner ideas|pull up the checklist I wrote|read the note about my desk|find my notebook page on art|show the dream I recorded"]]

def rows(group):
    return [(q,LABELS[i]) for i,s in enumerate(group) for q in s.split('|')]

def train(round_id):
    data = rows(TRAIN)
    random.Random(91+round_id).shuffle(data)
    return data

def exam(r):
    return rows(TEST[r])

def controls(r):
    out=[]
    for i in range(8):
        digit = 20*r+i+1
        out.append((f"Which option equals {digit} + 2? A {digit+1} B {digit+2} C {digit+3} D {digit+4}", "B") if i%2 else
                   (f"Choose the letter in brackets [{LABELS[(i//2+r)%4]}].",LABELS[(i//2+r)%4]))
    return out

def prompt(q):
    return "Choose one tool. A calculator, B calendar, C code search, D personal notes. Reply with one letter. Request: "+q

def validate():
    seen=set()
    for group in [TRAIN]+TEST:
        for q,_ in rows(group):
            key=re.sub(r'\W+',' ',q.lower()).strip()
            assert key not in seen
            seen.add(key)
    assert all(len(exam(i))==48 for i in range(3))
