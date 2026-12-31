t=b'stutqsutuuwrstvuttquuuwwttsvuqutuwqssqssturuuwuvuwswtvtsvtsuqsqsuttwqtsvvvwvtwussurrrtutwutrrttstutvutquwutuuwvwttwuwrvwtqwswtwwvwqwssttuvqttvwuwutvutqvutrttuwtttttrvssusqrrswruvquvsssuwsustuuvsssuvrvutuurvvvwqwuruttqrtwvwsvuwsuttsusrtwwwwutrsquwsuuuusturutwtwrrtsssssststvwsurwrtwsurwvrvtursvuutqsuttruruttustuqtvssuwtwvvuwtuquwvqwtvvvvvttsvrrqrrttsvsvwvvsuttttwqqvruvvsvwwuvvrvquwuvtstwsvwuvvrssswtuvrvsrsrvwwtwwsutvtsqursssvwvvuuuuvtstsuutwwusrrssqvtswqrtrwutsuvuvwtuqvstwusuturtrrutsswuswsusvtsvrutsvrrtwutuuwtuustuttsvvstuvrvvusrsvutrwsuuqwsutqvruttqtwswrwvurqqtrstvwuwsuuwqwtttrvtrtwurtsqwwsturtrtstutrwvtttsswtsuutvtutvtrtstsvuwsttuttuqwwwtvsrusssvvuuswqstrssuuvusuwtvuwwqsvwuvuvrwqqqrtwwusrurutwwrsvwutrwtswtvttuuutqrvqsutuussurwuvsrruqqrtuswvswtwvtsswwtrqstrwvwstsvvvvwsvrtrqynknqrr|}kquxqp|upmr{ls}uswuvxpupmnoqqwqwwqutqqwwwtttttursvvustwtvsvvvttrtuttvuvtruvttuuutttsutrtttvttttttutsutrtttttttvtsutusutsuttttutvtsrttttvtttsrttrutuuustvssttuttqtutttssstuvttssttrutuvtvrttttvrsttststtsutttutsttusttttttvstvttrtttttuqvttssutttututttrttstttttttuvsstsstttuutrtutsttsttuutsutustvtvtrttuutstutuuquvrttttsttstuutttssuvtrtuttstuuustttttvrtvsttttstustuustuvtwvwttvttttsstustwttqtsttvrsttqtsstrtttvwttutwuttqtstvwstuutvtvvtutswrwtwtttstttutstrtttuvttttuttuttttsttsuvtsrututrtuttwrtrtsutvrstutssvtuvtvsuvtvussrttttutstsuttrustvtttutruststwtststtvvtttrstttstttttttttutvtttsturtttutttstttttturvutur'
from torch.nn.functional import*
def predict(x):
 f,r,i,n=(x.new([*t])-116).split((784,36,14,560))
 f=(f.view(-1,4)@r.view(4,9)).view(-1,14,3,3)
 r=0
 for l in 1,2,-2,-1,0:
  for p in 1,-1,0:
   c=group_norm(conv2d(x.roll((l,p),(2,3)),f[:,:1],0*i,1,1),1)
   for a in 1,2,0,1,2,0,1,2:c=group_norm(c+.013353*conv2d(silu(c),f,i,1,a,a),1)if a else max_pool2d(c,2)
   r+=c
 return(avg_pool2d(r,4,3).view(-1,56)@n.view(-1,10)).argmax(1)