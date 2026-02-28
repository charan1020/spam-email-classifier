import re
import string
def clean_text(text):
    #convert to lowercase
    text=text.lower()
    #remove numbers
    text=re.sub(r'\d+','',text)
    #remove punctuation
    text=text.translate(str.maketrans('','',string.punctuation))
    #remove extra spaces
    text=re.sub(r'\s+',' ',text)
    #remove leading and trailing spaces
    text=text.strip()
    return text
