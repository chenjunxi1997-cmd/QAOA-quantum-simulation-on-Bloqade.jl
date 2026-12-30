from pathlib import Path
assert Path('budget.cpp').read_text().count('mode==2?4:7')==1
Path('single.cpp').write_text(Path('budget.cpp').read_text().replace('mode==2?4:7','mode==2?4:(mode>4?mode:7)'))
p=Path('budget.py').read_text().replace('budget.so','single.so').replace("'C7','direct'","'C7','direct','C5','C6'").replace('140302','140303').replace('permutation(5)','permutation(7)').replace('times[-5:]','times[-7:]').replace('==3400','==4760').replace('==150','==210').replace("'scan.csv'","'scan2.csv'").replace("'times.csv'","'times2.csv'").replace("'timing'","'timing2'")
Path('single.py').write_text(p)
p=Path('budget_analysis.py').read_text().replace("'C7','direct'","'C7','direct','C5','C6'").replace("'timing'","'timing2'").replace("read('times')","read('times2')").replace("read('scan')","read('scan2')").replace("==3400","==4760").replace("==150","==210")
for name in ['runtime','bench_rows','bench_graph','bench','ratios']:p=p.replace("'"+name+"'","'"+name+"2'") if name!='bench' else p.replace("write(a,'bench')","write(a,'bench2')")
Path('single_analysis.py').write_text(p)
