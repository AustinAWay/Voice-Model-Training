"""Read only curator-accepted cue–experiencer relations with verifiable offsets."""
import hashlib
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

def import_roles(archive, protected):
    with zipfile.ZipFile(archive) as z:
        root=ET.fromstring(z.read('reman/reman-version1.0.xml'))
    output={'train':[],'validation':[]};counts=Counter();seen=set()
    for d in root:
        author=d.get('author');text=d.findtext('text')
        simplified=unicodedata.normalize('NFKD',author).encode('ascii','ignore').decode().lower()
        if any(x in simplified for x in ('austen','bronte','dickens','shaw, george','wilde, oscar','ibsen')) or not simplified.strip() or 'anonymous' in simplified:
            counts['reserved_or_unknown_author']+=1;continue
        if text in seen or any(len(line)>24 and line.casefold() in text.casefold() for line in protected):
            counts['duplicate_or_heldout_match']+=1;continue
        spans={}
        for s in d.findall('adjudicated/spans/span'):
            a,b=int(s.get('cbegin')),int(s.get('cend'))
            if text[a:b]!=s.text:
                counts['unverified_source_offsets']+=1;continue
            spans[s.get('annotation_id')]=dict(start=a,end=b,text=s.text,type=s.get('type'),modifier=s.get('modifier'),annotators=s.get('annotatorId').split('|'))
        relations=[]
        for edge in d.findall('adjudicated/relations/relation'):
            if edge.get('type')!='experiencer':continue
            cue=spans.get(edge.get('source_annotation_id'));who=spans.get(edge.get('target_annotation_id'))
            if not cue or not who or who['type']!='character' or cue['type'] not in {'anger','joy','fear','sadness','disgust','anticipation','trust','surprise'}:continue
            relations.append(dict(cue=cue,experiencer=who,relation_annotators=edge.get('annotatorId').split('|')))
        if relations:
            seen.add(text)
            split='validation' if int(hashlib.sha256(simplified.encode()).hexdigest()[:8],16)%5==0 else 'train'
            output[split].append(dict(id=d.get('doc_id'),book=d.get('book_title'),author=author,text=text,relations=relations))
    assert not {r['author'] for r in output['train']}&{r['author'] for r in output['validation']}
    return output,dict(counts)
