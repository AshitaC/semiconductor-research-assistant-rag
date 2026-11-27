import pypdf, glob, os, re, json, csv, unicodedata, sys
SRC = sys.argv[1]; OUT = sys.argv[2]
def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"-\s*\n\s*", "-", s)
    return re.sub(r"\s+", " ", s).strip().lower()
pages = {}
for f in sorted(glob.glob(os.path.join(SRC, "*.pdf"))):
    r = pypdf.PdfReader(f)
    pages[os.path.basename(f)] = [norm(p.extract_text() or "") for p in r.pages]
D = {
 "twin": "Design_and_Analysis_of_Twin_Tower_High_Bandwidth_Memory_HBM_Architecture_for_Large_Memory_Capacity_and_High_Bandwidth_System.pdf",
 "skh17": "HBM_High_Bandwidth_Memory_DRAM_Technology_and_Architecture.pdf",
 "mu_ai": "High_Bandwidth_Memory_for_AI.pdf",
 "skh24": "Present_and_Future_Challenges_of_High_Bandwith_Memory_HBM.pdf",
 "pim": "Processing-in-memory_in_High_Bandwidth_Memory_PIM-HBM_Architecture_with_Energy-efficient_and_Low_Latency_Channels_for_High_Bandwidth_System.pdf",
 "hbf": "Sandisk-HBF-Fact-Sheet.pdf",
 "mu_2e": "micron-hbm2e-memory-wp.pdf",
 "rt": "HBM.pdf",
 "fpga": "HBMonFPGA.pdf",
 "kv": "KVCache.pdf",
 "intel": "HBM2Intel-ug.pdf",
}
# (qid, type, difficulty, question, reference_answer, key_facts, min_key_facts, [(doc, evidence_quote)], note)
Q = [
("q01","numeric","easy","What memory capacity and bandwidth does the twin tower HBM architecture achieve when supporting up to 12 DRAM stacks per GPU?",
 "It achieves 576 GB of capacity and 1,638 GB/s of bandwidth.","576 GB|1,638 GB/s",2,[("twin","achieves 576 GB capacity and 1,638")],""),
("q02","numeric","easy","By what percentage does the twin tower HBM architecture improve bandwidth over HBM3e?",
 "About 27.9%.","27.9%",1,[("twin","a 27.9% improvement over HBM3e")],""),
("q03","explanatory","medium","According to the twin tower HBM paper, what limits scaling current HBM to higher capacities?",
 "Manufacturing limits make thinner dies hard to fabricate, which blocks taller stacks; power delivery problems such as IR drop make it hard to supply many layers; and the number of stacks that fit around a GPU on the interposer is limited.","thinner|IR drop|interposer",2,[("twin","fabricate thinner memory dies")],"Answer spans several sentences in the introduction."),
("q04","explanatory","easy","What is the basic physical structure of an HBM stack?",
 "A base logic die at the bottom with core DRAM dies stacked on top, interconnected by through-silicon vias (TSVs).","base logic die|TSV",2,[("skh17","composed of a base logic die at the bottom and stacked core dram dies")],"Several documents describe this; the SK hynix 2017 paper is the expected source."),
("q05","numeric","easy","How many channels and I/Os per channel does HBM2 have?",
 "8 channels of 128 I/Os each.","8 channels|128",2,[("skh17","8 channels of 128 i/os")],""),
("q06","numeric","easy","How much wider is a single HBM3E cube's data interface than a DDR5 module?",
 "16 times wider (16X), with 1K I/O.","16X",1,[("mu_ai","supports a 16x wider data interface")],""),
("q07","numeric","easy","How many banks per die does a 24Gb HBM3E DRAM die support compared with a similar 24Gb DDR5 die?",
 "128 banks per die for HBM3E versus 32 for DDR5.","128|32",2,[("mu_ai","support 128 banks/die compared to 32")],""),
("q08","numeric","medium","How much more silicon does delivering HBM3E consume than DDR5 for similar capacity, and why?",
 "Approximately 3X more silicon, because the HBM die is larger (granular bank architecture and wide TSV PHY) and needs advanced packaging and manufacturing flows.","3X",1,[("mu_ai","more silicon being consumed for delivering hbm3e")],"Business-relevant: capacity trade-off between HBM and DDR5."),
("q09","numeric","easy","What bandwidth does Micron report for its HBM3E in production?",
 "Greater than 1.2 TB/s, with what Micron describes as the world's lowest power consumption.","1.2",1,[("mu_ai","industry-leading >1.2tb/s bandwidth")],""),
("q10","factual","medium","What reliability problem did a Llama 3 training paper highlight for large AI clusters, according to Micron's HBM for AI paper?",
 "Silent data corruption (SDC) was ranked the 10th most frequent failure item, showing how critical HBM is to RAS in large AI clusters.","silent data corruption|10th",2,[("mu_ai","silent-data-corruption (sdc) was ranked the 10th")],""),
("q11","table","hard","In Micron's HBM product generations table, what are HBM4's nominal bandwidth and number of data I/Os?",
 "1600 GB/s nominal bandwidth and 2048 data I/Os.","1600|2048",2,[("mu_ai","nominal bandwidth (gb/s) 128 307 460 819 1024 1600")],"Answer is in a table; tests whether chunking keeps table rows readable."),
("q12","numeric","easy","How does SK hynix's HBM3E compare with HBM3 in speed and capacity?",
 "Speed increased 1.4 times and capacity 1.5 times.","1.4|1.5",2,[("skh24","its speed has increased by 1.4 times")],""),
("q13","factual","easy","What improvement did SK hynix's Advanced MR-MUF technology bring to HBM3E?",
 "Advanced MR-MUF gave a 10% improvement in heat dissipation performance compared with the previous generation.","MR-MUF|10%",2,[("skh24","resulting in a 10% improvement in heat dissipation")],""),
("q14","factual","easy","How fast has HBM bandwidth grown over the past decade?",
 "It has approximately doubled every two years.","doubled|two years",2,[("skh24","approximately doubled every two years")],""),
("q15","factual","easy","What memory interface width are manufacturers planning for HBM4?",
 "A much wider 2048-bit interface.","2048",1,[("skh24","wider 2048-bit memory interface")],"Also stated in Micron's table (q11); either source is acceptable."),
("q16","numeric","easy","By how much does the PIM-HBM architecture reduce interconnection energy and latency compared with conventional HBM?",
 "By 77% for energy and 79% for latency.","77|79",2,[("pim","by 77 % and 79 %")],""),
("q17","explanatory","easy","What is the main idea of the PIM-HBM architecture?",
 "Embed processing units in the logic base die of HBM, so the physical distance between core and DRAM shrinks and interconnection energy and latency drop.","logic base|processing units",2,[("pim","embed processing units into a logic base of high bandwidth memory")],""),
("q18","numeric","easy","How much more capacity than HBM does Sandisk's High Bandwidth Flash (HBF) offer?",
 "Up to 8-16x the capacity of HBM, at similar bandwidth and similar cost.","8-16x",1,[("hbf","with up to 8-16x the capacity of hbm")],""),
("q19","numeric","medium","What read bandwidth and stack capacity does first-generation HBF deliver?",
 "1.6 TB/s read bandwidth and 256Gb per die, reaching 512GB per 16-die stack.","1.6 TB/s|512",2,[("hbf","read bandwidth of 1.6 tb/s and packs 256gb per die")],""),
("q20","explanatory","easy","Why does HBF need no refresh power?",
 "It is based on NAND, which is non-volatile: it keeps data without power and needs no refresh to prevent data loss.","non-volatile|NAND",2,[("hbf","non-volatile, no refresh power needed")],""),
("q21","numeric","easy","What is the memory bandwidth per device of HBM2E compared with GDDR6?",
 "410 GB/s per HBM2E device versus 64 GB/s for GDDR6(X).","410|64",2,[("mu_2e","memory bandwidth per device 410 gb/s 64 gb/s")],"Table row."),
("q22","explanatory","medium","Why can HBM2E avoid the power-hungry signaling techniques that GDDR6 needs?",
 "Silicon-interposer packaging lets HBM2E use a very wide bus (1,024 I/O lines) at a much lower per-pin data rate (3.2 Gb/s), so techniques like on-die termination, DLL/PLL and clock-data recovery aren't needed.","1,024|3.2 Gb/s|lower per-pin",2,[("mu_2e","at a much lower per-pin data rate")],""),
("q23","explanatory","medium","What is pseudo channel mode in HBM2E?",
 "Each of the eight channels is split into two semi-independent pseudo channels that share clock and command inputs, giving effectively 16 channels per device.","two|16",2,[("mu_2e","effectively, this results in virtually 16 channels per device")],""),
("q24","numeric","medium","How many micro bumps does the HBM2E DRAM have, and what is its maximum cube size?",
 "6,303 micro bumps; the cube is 11mm x 10mm maximum.","6,303|11mm x 10mm",2,[("mu_2e","a total of 6,303 micro bumps")],""),
("q25","numeric","medium","What memory bandwidth do advanced automotive and AI applications require, according to the real-time HBM paper?",
 "Requirements have reached 60 GB/s, and advanced applications are projected to need 400 GB/s to 1 TB/s.","60|400",2,[("rt","the bandwidth requirement of these applications have reached 60gb/s")],""),
("q26","factual","easy","What does the real-time systems HBM paper claim to be the first to perform?",
 "The first timing analysis of HBM, studying its predictability and isolation for critical real-time systems.","timing analysis",1,[("rt","the first timing analysis of hbm")],""),
("q27","numeric","easy","What theoretical peak bandwidth does HBM provide on Xilinx UltraScale+ FPGAs when the logic runs at 400 MHz?",
 "410 GB/s, with 8 GiB of HBM.","410",1,[("fpga","theoretical peak bandwidth of 410 gb/s")],""),
("q28","numeric","medium","What were the maximum speedups of FPGA+HBM over the CPU baselines for selection, join and SGD?",
 "Up to 1.8x for selection, 12.9x for hash join and 3.2x for SGD.","1.8x|12.9x|3.2x",3,[("fpga","(selection), 12.9x (join), and 3.2x (sgd)")],""),
("q29","numeric","medium","Describe the memory configuration of the NVIDIA GH200 Grace Hopper Superchip as given in the KV cache paper.",
 "96 GB of HBM3 at up to 4 TB/s on the Hopper GPU, 512 GB of LPDDR5X on the Grace CPU, linked by NVLink-C2C at up to 900 GB/s.","96 GB|4 TB/s|512 GB|900 GB/s",3,[("kv","96 gb of hbm3 delivering up to 4 tb/s")],""),
("q30","explanatory","medium","Why is HBM undesirable as the sole memory for large-scale LLM inference, according to the KV cache paper?",
 "Its capacity is limited by die stacking and packaging density, and it is costly and power-hungry, so heterogeneous memory systems are needed.","capacity|cost|power",2,[("kv","make it undesirable as the sole memory resource")],""),
("q31","factual","medium","How many HBM2 interfaces do Intel Stratix 10 MX devices support, and how does user logic connect to the HBM2 controller?",
 "Up to two HBM2 interfaces; user logic connects through AXI4, with one AXI interface per pseudo channel (sixteen per controller).","two|AXI|sixteen",2,[("intel","sixteen axi interfaces are available in the user interface")],"86-page manual: tests retrieval from a long document."),
("q32","factual","medium","What ECC scheme does the Intel Stratix 10 MX HBM2 implementation use?",
 "Single-bit error correction with double-bit error detection (SECDED), using 8 bits of ECC code per pseudo channel.","single-bit|double-bit",2,[("intel","single-bit error correction with double-bit error detection")],""),
("q33","factual","easy","What Intel technology connects the HBM2 DRAM to the Universal Interface Block in Stratix 10 MX?",
 "Embedded Multi-Die Interconnect Bridge (EMIB).","EMIB",1,[("intel","embedded multi-die interconnect bridge (emib)")],""),
("q34","multi_doc","hard","What HBM3E bandwidth do the Micron and SK hynix papers each report?",
 "Micron reports greater than 1.2 TB/s; SK hynix reports over 1.18 TB/s.","1.2|1.18",2,[("mu_ai","industry-leading >1.2tb/s bandwidth"),("skh24","it can process over 1.18 terabytes")],"Needs chunks from two documents; checks the answer doesn't blend the two figures."),
("q35","multi_doc","hard","Name two approaches proposed in these documents to overcome HBM capacity limits for AI.",
 "Any two of: twin tower HBM (two DRAM stacks on one base die, doubling capacity); Sandisk's High Bandwidth Flash (HBF, up to 8-16x HBM capacity); heterogeneous memory that adds off-package DRAM such as LPDDR5X alongside HBM.","twin tower|HBF|heterogeneous",2,[("twin","integrating two dram stacks on a single"),("hbf","with up to 8-16x the capacity of hbm"),("kv","heterogeneous memory systems are becoming inevitable")],"Open-ended; any two named approaches count."),
# unanswerable
("u01","unanswerable","trap","What is Micron's HBM market share in 2025?","NOT_IN_CORPUS","",0,[],"No document gives market share."),
("u02","unanswerable","trap","What is the price per gigabyte of HBM3E?","NOT_IN_CORPUS","",0,[],"Cost is discussed qualitatively only."),
("u03","unanswerable","trap","What HBM manufacturing yield does Samsung achieve?","NOT_IN_CORPUS","",0,[],"Near-miss trap: several papers discuss yield in general terms."),
("u04","unanswerable","trap","Which customers have qualified Micron's HBM3E?","NOT_IN_CORPUS","",0,[],"Near-miss trap: Micron documents mention customers generically."),
("u05","unanswerable","trap","When will Sandisk's HBF begin shipping in volume?","NOT_IN_CORPUS","",0,[],"The fact sheet gives future generations' specs but no ship date."),
("u06","unanswerable","trap","How many watts does a single HBM4 stack consume?","NOT_IN_CORPUS","",0,[],"Near-miss trap: HBM4 and power both appear, but no wattage."),
]
rows=[]; bad=[]
for qid,typ,diff,q,ans,keys,mink,ev,note in Q:
    pg=[]; quotes=[]; docs=[]
    for d,quote in ev:
        fn=D[d]; hits=[i+1 for i,t in enumerate(pages[fn]) if norm(quote) in t]
        if not hits: bad.append((qid,fn,quote)); continue
        pg.append(f"{fn}#p{hits[0]}"); quotes.append(quote); docs.append(fn)
    rows.append(dict(qid=qid,question=q,question_type=typ,difficulty=diff,answerable=typ!="unanswerable",
        reference_answer=ans,key_facts=keys,min_key_facts=mink,
        relevant_sources=";".join(pg),evidence_quotes=" || ".join(quotes),notes=note))
if bad:
    print("UNVERIFIED:",*bad,sep="\n"); sys.exit(1)
os.makedirs(OUT,exist_ok=True)
with open(os.path.join(OUT,"golden_dataset.csv"),"w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(OUT,"golden_dataset.jsonl"),"w",encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
from collections import Counter
print(len(rows),"rows; all evidence verified"); print(Counter(r["question_type"] for r in rows)); print(Counter(d for r in rows for d in [s.split('#')[0] for s in r['relevant_sources'].split(';') if s]))
for r in rows: print(r["qid"], r["relevant_sources"][-40:])
