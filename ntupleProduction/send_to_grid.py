import os
from itertools import product

def find_dataset(lumi, back, fskim, txt_file="dataset_list.txt"):
    "lumi string, background type, and fskim code inputs: path return"
    key = f"MC16rd-proc16_{lumi}_{back}_skim_{fskim}_v"
    with open(txt_file) as f:
        matches = [line.strip() for line in f if key in line]
    if not matches:
        raise ValueError(f"No dataset for lumi={lumi}, back={back}, fskim={fskim} in {txt_file}")
    return max(matches, key=lambda path: int(path.rsplit("_v", 1)[1]))

#script_name = "neutral_Dstlnu_ntupleProd.py"
script_name = "neutral_Kstrellell_ntupleProd.py"

debug = False

#"""
f_skim_Kll_dict = {
    "f_EWP_p1": 72000100, #has BtoXll, BtoXll_LFV, BtoXgamma, etc. 
    #"f_bhadronic_p2": 74000200, # has "BtoHadTracks"
}
f_skim_Dlnu_dict = {
    "f_SLME_p1": 71000100, #has SLUntagged, PRsemileptonicUntagged, BtoDl_and_ROE_e_or_mu_or_lowmult, B0toDstarl_Kpi_Kpipi0_Kpipipi
}
#"""


lumi_type = ["4S"]#, "4S_offres"]
back_type_list = ["BB", "udsctau"]

release = "release-08-01-05"


for mode in ["e", "mu"]:
    filetag = ""
    if "Dstlnu" in script_name:
        filetag = f"Dst{mode}nu"
        fskim_list = [value for key, value in f_skim_Dlnu_dict.items()]
        
    elif "Kstrellell" in script_name:
        filetag = f"Kst{mode}{mode}"
        fskim_list = [value for key, value in f_skim_Kll_dict.items()]
    project_base = f"261204{mode}{filetag[0:3]}"
    for lumi, back, fskim in product(lumi_type, back_type_list, fskim_list):
            project_name = f"{lumi}_{back}{str(fskim)[0:3]}_" + project_base 
            inputfile = find_dataset(lumi, back, fskim)

            command =  "gbasf2 %s -p %s -i %s -s %s --banned_site LCG.IPHC.fr --resource_tag EL7orEL8 --evtpersec 20"%(script_name, project_name, inputfile, release ) 
            if debug == True: 
                command = command + " --dryrun "
            command = command + " --basf2opt='%s' "%(mode)
            print(command)
            os.system(command)

            
