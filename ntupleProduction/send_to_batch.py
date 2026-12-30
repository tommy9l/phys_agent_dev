import os


script_name = "neutral_Dstlnu_ntupleProd.py"

#script_name = "neutral_Kstrellell_ntupleProd.py"

#default settings run over desired sample

for mode in ["e", "mu"]:
    filetag = ""
    if "Dstlnu" in script_name:
        filetag = f"Dst{mode}nu"
        
    elif "Kstrellell" in script_name:
        filetag = f"Kst{mode}{mode}"
    
    # signal? 
    basf2_command = f"basf2 {script_name} {mode}"
    bsub_command = f"bsub -q s -n 2 -o {filetag}.log '{basf2_command}'"
    #os.system(basf2_command)
    #os.system(bsub_command)

    # mixed background? 
    basf2_command = f"basf2 {script_name} {mode} -i ../data/mixed_mdst.root -o ../data/mixed_{filetag}_ntuple.root"
    bsub_command = f"bsub -q s -n 2 -o {filetag}_qqbar.log '{basf2_command}'"
    #os.system(basf2_command)
    #os.system(bsub_command)

    if "Kstrellell" in script_name:
        if "neutral" in script_name:
            rootprefix = "B0"
        else: 
            rootprefix = "B"
        for rootsuffix in ["JpsiKst", "psi2SKst"]:
            rootname = f"{rootprefix}_{rootsuffix}"
            # mixed control sample? 
            basf2_command = f"basf2 {script_name} {mode} -i ../data/{rootname}_mdst.root -o ../data/{rootname}_{filetag}_ntuple.root"
            bsub_command = f"bsub -q s -n 2 -o {filetag}_{rootname}.log '{basf2_command}'"
            #os.system(basf2_command)
    if "Dstlnu" in script_name: 
        if "neutral" in script_name:
            rootprefix = "B0"
        else: 
            rootprefix = "B"
        for rootsuffix in [ "Dststlnu"]:#, "Ds1Kmunu", "DsstKstmunu", "DsK1munu"]:
            rootname = f"{rootprefix}_{rootsuffix}"
            # mixed control sample? 
            basf2_command = f"basf2 {script_name} {mode} -i ../data/{rootname}_mdst.root -o ../data/{rootname}_{filetag}_ntuple.root"
            bsub_command = f"bsub -q s -n 2 -o {filetag}_{rootname}.log '{basf2_command}'"
            os.system(bsub_command)



