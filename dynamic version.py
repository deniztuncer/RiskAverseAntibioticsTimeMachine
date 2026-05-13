from gurobipy import Model,GRB,quicksum, LinExpr
import time
import heapq
import random
import itertools 
import pandas as pd
from random import seed,randrange
import numpy as np
from math import ceil
from matplotlib import pyplot as plt
from joblib import Parallel, delayed
import networkx as nx
import sys
from json import loads

linecounter = 1
tol=1.0e-6

clusterlist = []
globalcutlist = []
evaluatedsolns = []

def tobaseten(sol,K):
    sum = 0
    for i in range(len(sol)):
        sum += pow(K,i)*sol[i]
    return sum

def readdata():
    
    thedata = pd.ExcelFile("thedata.xlsx")
    
    sheetnames = list(thedata.sheet_names)
    
    names = []
    
    for i in range(1,len(sheetnames)):
        names.append(sheetnames[i])
    
    
    growthrates = list()
    
    dflist = list()
    
    for i in range(len(names)):
        df = thedata.parse(names[i])
        df = df.iloc[: , :16]
        dflist.append(df)
        
    dflist.append(None)
    
    for i in range(len(names)):
        if names[i][-3:] == 'rr1' and names[i+1][-3:] == 'rr2':
            df1= dflist[i+1]
            growthrates.append(df1.values.tolist())
            i=i+1
        if names[i][-3:] == 'rr1' and names[i+1][-3:] == 'rr1':
            growthrates.append(dflist[i].values.tolist())
        
    
    return growthrates


def ConvertBase10(x, base=2):
    L=len(x)
    y=0
    z=1
    for i in range (1,L+1):
        y += z*x[L-i]
        z *= base
    return y

def ConvertBase2(x, ND):
    x=bin(x)
    L=len(x)-2
    y=[0 for i in range(ND-L)]
    for i in range (0,L):
        y.append(int(x[2+i]))
    return y

def NormalizeMatrix(T):
    n=len(T)
    for i in range(n):
        rowSum=0
        for j in range(n):
            rowSum=rowSum+T[i,j]
        
        if rowSum == 0:
            T[i,i] = 1
        else:
            for j in range(n):
                T[i,j]=T[i,j]/rowSum
    
    return T

def CreateProbMatrix(growth, labels, matrixType):
    n = len(growth)
    T = np.matrix(np.zeros((n, n)))
    i = 0
    for label_i in labels:
        j = 0
        for label_j in labels:
            if IsNeighborLog(label_i, label_j) == True:
                rate = growth[j] - growth[i]
                if rate > 0:
                    if matrixType == "epm":
                        rate = 1
                    T[ConvertBase10(label_i), ConvertBase10(label_j)] = rate
            j = j + 1
        i = i + 1
    return NormalizeMatrix(T)

def takeaverage(T_matrices,K,D):
    
    S = len(T_matrices[0])
    
    
    tlist = list()
    
    for k in range(K):
        avgmat = np.matrix(np.zeros((D,D)))
        for s in range(S):
            avgmat = avgmat + T_matrices[k][s]
        avgmat = avgmat * 1/S
        alist = list()
        alist.append(avgmat)
        tlist.append(alist)
        
    return tlist
            
def ParallelMatrix(S,D,k,growthrates,labels,matrixType):
    T_mat = list()
    repno = len(growthrates[k])
    for s in range(S):
        randomlist = [randrange(repno) for d in range(D)]
        T_mat.append(CreateProbMatrix([growthrates[k][randomlist[i]][i] for i in range(D)],labels,matrixType))
    return T_mat
                
def ReadMiraetalMatrix(matrixType,sampleSize,tallflag,noise=None):
    
    growthrates = readdata()
    
    labels = [[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1],[0,0,1,1],[1,1,1,0],[1,1,0,1],[1,0,1,1],[0,1,1,1],[1,1,1,1]]

    S = sampleSize
    K = len(growthrates)
    D = len(labels)
    
    if noise != None:
        
        
        # print(growthrates[0][0])
                
        #adding noise:
        for elt in growthrates:
            for i in range(len(elt)):
                for j in range(len(elt[i])):
                    elt[i][j] += elt[i][j]*0.01*random.uniform(1, 5)
                
        print(growthrates[0][0])
    
    results = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthrates,labels,matrixType) for k in range(K))

    
    if tallflag:
        return labels, results, "Mira et al " + str(matrixType)  
    
    averagedT = takeaverage(results,K,D)
        
    return labels, averagedT, "Mira et al " + str(matrixType)                

def IsNeighborLog(iLog, jLog):
    nLog=len(iLog)
    diff=0
    for h in range(nLog):
        diff = diff + abs(iLog[h]-jLog[h])
    if diff == 1:
        return True
    else:
        return False
        
def IsNeighbor(i,j,nLog):
    return IsNeighborLog(ConvertBase2(i,nLog), ConvertBase2(j,nLog))
    
    
def BigMFormulation(model, Lambda, N,T_matrices, p, Uf_vars):
    
    r,d = p.shape
    K = len(T_matrices)
    
    #for first position:
    model.addConstrs(p[i,j]==Uf_vars[0][i,j] for i in range(r) for j in range(d))
    
    for n in range(1,N+1):
        for k in range(K):
            model.addConstrs((Lambda[n,k]-1 <= Uf_vars[n][i,j] - quicksum(Uf_vars[n-1][i,l]*T_matrices[k][l,j] for l in range(d)) for i in range(r) for j in range(d)) ,name = "lhs")
            model.addConstrs((Uf_vars[n][i,j] - quicksum(Uf_vars[n-1][i,l]*T_matrices[k][l,j] for l in range(d)) <= 1 - Lambda[n,k] for i in range(r) for j in range(d)) ,name="rhs" )

    for n in range(1,N+1):
        model.addConstr( quicksum(Uf_vars[n][0,j] for j in range(d)) == 1 )
        
    
def ComputeExactObjective(p, q, T_ordered):
    M=len(T_ordered)
    u=np.matrix(p)
    for m in range(M):
        u=u*T_ordered[m]
    return (u*np.transpose(q))[0,0]

    
def eval_t_calculator(matrixType,sz_eval,sz_eachT):
    
    growthrates = readdata()
    
    labels = [[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1],[0,0,1,1],[1,1,1,0],[1,1,0,1],[1,0,1,1],[0,1,1,1],[1,1,1,1]]
    
    S = sz_eval
    K = len(growthrates)
    D = len(labels)
    
    eval_T = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthrates,labels,matrixType) for k in range(K))
    
    evalT = takeaverage(eval_T,K,D)
    
    S = sz_eachT
    
    eachT = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthrates,labels,matrixType) for k in range(K))
    

    return evalT,eachT

def tdivider(tmatrices,batchsize,batchnumber):
    
    K = len(tmatrices)
    
    t_to = batchnumber*batchsize
    t_from = t_to - batchsize
    
    tlist = range(t_from,t_to)
    
    t_mat = []
    
    for k in range(K):
        insidelist = []
        for t in tlist:
            insidelist.append(tmatrices[k][t])
        t_mat.append(insidelist)
        
    return t_mat

def tassigner(tmatrices,batchids):
    
    K = len(tmatrices)
    t_mat = []
    
    for k in range(K):
        insidelist = []
        for s in batchids:
            insidelist.append(tmatrices[k][s])
        t_mat.append(insidelist)
        
    return t_mat


def parallelevaluate(solution,p,alphavalue,T_matrices,N,q):
    calculations = []
    for s in range(len(T_matrices[0])):
        u = np.matrix(p)
        for n in range(N):
             u=u*T_matrices[solution[n]][s]
        calculations.append((u*np.transpose(q))[0,0])
    heapq.heapify(calculations)
    smallestvals = heapq.nsmallest(int(alphavalue*len(T_matrices[0])),calculations)
    obj = sum(smallestvals)/len(smallestvals)
    return obj
    
def neighborfinder(gen1,gen2):
    dif = 0
    for i in range(len(gen1)):
        if gen1[i] != gen2[i]:
            dif += 1
            
    if dif == 1:
        return True
    else:
        return False

def canreturntowild(n,gen):
    if sum(gen) <= n:
        return True
    else:
        return False

def relevantstatesfinder(N,initgen):
   
    genotypes =[[0,0,0,0],[0,0,0,1],[0,0,1,0],[0,0,1,1],[0,1,0,0],[0,1,0,1],[0,1,1,0],[0,1,1,1],[1,0,0,0],[1,0,0,1],[1,0,1,0],[1,0,1,1],[1,1,0,0],[1,1,0,1],[1,1,1,0],[1,1,1,1]]

    if sum(initgen) > N:
        return []

    relevantstates = [initgen]
    
    while N >= 1:
        candidatestates = []
        for gen in genotypes:
            for state in relevantstates:
                if neighborfinder(gen,state):
                    if canreturntowild(N-1,gen):
                        if gen not in relevantstates and gen not in candidatestates:
                            candidatestates.append(gen)
        relevantstates+=candidatestates

        N = N-1
    
    if [0,0,0,0] in relevantstates:
        relevantstates.remove([0,0,0,0])
    
    return relevantstates



def timeinvariantlp(N,d,K,tmat,initgenotype,genotypes,alpha,ngclist):
    m = Model()
    m.setParam('MIPGapAbs', 0.001)
    m.setParam('OutputFlag', False)
    m.setParam("TimeLimit", 7200.0)
    
    
    H = len(tmat[0])
    
    relevantstates = relevantstatesfinder(N, initgenotype)
    
    if len(relevantstates) == 0:
        print("infeasible")
        return None
    
    Idt = K-1
    
    K_i = []
    
    
    # riskaverse - 0.05
    
    # Klist = [[Idt],
    # [0,1,5,14,15,Idt],
    # [0,1,18,Idt],
    # [0,22,Idt],	
    # [2,Idt],
    # [5,6,14,Idt],
    # [2,9,18,Idt],
    # [0,15,Idt],
    # [13,14,Idt],
    # [2,6,18,Idt],
    # [0,2,5,6,11,15,21,Idt],
    # [2,6,19,21,Idt],
    # [6,9,16,20,21,Idt],
    # [0,6,Idt],
    # [9,15,17,Idt],
    # list(range(0,24))]

    
    
    # riskaverse - 0.2
    
    # Klist = [[Idt],
    # [0,1,5,14,15,Idt],
    # [0,1,Idt],
    # [8,22,Idt],	
    # [2,Idt],
    # [5,14,Idt],
    # [18,Idt],
    # [15,Idt],
    # [0,8,14,Idt],
    # [2,6,18,Idt],
    # [0,5,6,9,15,22,Idt],
    # [2,20,Idt],
    # [6,9,21,Idt],
    # [0,Idt],
    # [0,15,Idt],
    # list(range(0,24))]


    
    # Klist = list(range(H))
    
    # riskaverse - 0.1
    # Klist = [[Idt],
    # [0,1,5,14,15,Idt],
    # [1,7,8,Idt],
    # [22,Idt],	
    # [2,Idt],
    # [5,6,14,Idt],
    # [1,18,Idt],
    # [15,17,Idt],
    # [14,21,Idt],
    # [2,6,18,Idt],
    # [0,6,9,15,22,Idt],
    # [2,20,Idt],
    # [6,9,14,21,Idt],
    # [0,6,Idt],
    # [6,15,22,Idt],
    # list(range(0,24))]
    
    
    
    #riskneutral
    # Klist = [ [Idt],
    #           [0,1,2,Idt],
    #           [0,1,8,Idt],
    #           [22,Idt],
    #           [2,19,Idt],
    #           [6,14,20,Idt],
    #           [18,Idt],
    #           [0,13,15,Idt],
    #           [0,2,8,14,Idt],
    #           [2,6,Idt],
    #           [0,1,5,6,21,22,Idt],
    #           [2,5,19,21,Idt],
    #           [14,16,21,Idt],
    #           [2,17,Idt],
    #           [15,Idt],
    #           list(range(0,24))]
    

    
    for gen in genotypes:
        if gen in relevantstates:
            # print(K)
            K_i.append(list(range(K)))
            # uncomment here for no filter
            # K_i.append(Klist[genotypes.index(gen)])
        else:
            K_i.append([int(K-1)])

            
    
    u = m.addVars(H,N+1,d,lb=0,ub=1, vtype=GRB.CONTINUOUS,name = "u")
    
    w = {}
    for h in range(H):
        for n in range(N+1):
            for i in range(len(genotypes)):
                for k in K_i[i]:
                    w[h,n,k,i] = m.addVar(lb=0,ub=1, vtype=GRB.CONTINUOUS)
    
    x = {}
    for i in range(len(genotypes)):
        for k in K_i[i]:
            x[k,i] = m.addVar(vtype=GRB.BINARY)
            
    
    initindex = genotypes.index(initgenotype)
    for h in range(H):
        for j in range(d):
            if j == initindex:
                m.addConstr(u[h,0,j] == 1 )
            else:
                m.addConstr(u[h,0,j] == 0 )
    for h in range(H):
        for n in range (1,N+1):
            for j in range(d):
                m.addConstr( u[h,n,j] == quicksum( tmat[k][h][i,j]*w[h,n-1,k,i] for i in range(d) for k in K_i[i]  ) )

    for h in range(H):
        for n in range (1,N+1):
            for i in range(d):
                for k in K_i[i]:
                    m.addConstr(w[h,n-1,k,i] <= x[k,i])
                

    for i in range(d):
        m.addConstr(quicksum(x[k,i] for k in K_i[i] )  == 1 )
    

    for h in range(H):
        for n in range (1,N+1):
            m.addConstr(quicksum(u[h,n,j] for j in range(d)) == 1)
    
    
    for h in range(H):
        for i in range(d):
            for n in range(1,N+1):
                m.addConstr(quicksum(w[h,n-1,k,i] for k in K_i[i] ) == u[h,n-1,i])
                
    if alpha < 1:  
         mu = m.addVars(H, vtype = GRB.CONTINUOUS, lb = 0, ub = GRB.INFINITY,name="mu_vars")
         duallambda = m.addVar(vtype = GRB.CONTINUOUS, lb = -GRB.INFINITY, ub = GRB.INFINITY, name = "duallambda")
         
         m.addConstrs( duallambda - mu[h] <= u[h,N,0] for h in range(H) )
         
         m.setObjective( duallambda - ( 1/(alpha*H) ) * quicksum(mu[h] for h in range(H) ),GRB.MAXIMIZE)
         
    if alpha == 1:
        m.setObjective(1/H * quicksum(u[h,N,0] for h in range(H)),sense=GRB.MAXIMIZE)
    
    if ngclist != None:
        for cut in ngclist:
            m.addConstr(quicksum(x[cut[i],i] for i in range(d)) <= d-1)
            
            
    for elt in globalcutlist:
        for ngcut in globalcutlist:
            cut = LinExpr()
            for i in range(len(ngcut)):
                if ngcut[i] in K_i[i]:
                    cut.add(x[ngcut[i],i])
                else:
                    cut.add(x[Idt,i])
            m.addConstr( cut <= d-1)
    
    m.optimize()
    
    yopt = list()
    for i in range(d):
        for k in K_i[i]:
            if x[k,i].X >= 0.8:
                yopt.append(k)
                
    optobj = m.objBound
       
    del m
    
    return optobj, yopt

def forwarddp(N,d,K,y,evalmat,initgenotype,genotypes,alpha):
    
    H = len(evalmat[0])

    nu = np.zeros((H,N+1,d))
    
    for h in range(H):
        nu[h,0,genotypes.index(initgenotype)] = 1
    for h in range(H):
        for n in range(1,N+1):
            for j in range(d):
                nu[h,n,j] = sum(evalmat[(y[i])][h][i,j]*nu[h,n-1,i] for i in range(d) )
    
    obj = []
    
    for h in range(H):
        obj.append(nu[h,N,0])
    
    heapq.heapify(obj)
    smallestelts = heapq.nsmallest(int(alpha*H), obj)
    avg = sum(smallestelts) / len(smallestelts)
    result = avg
    
    return result

def onescendynamicevaluate(N,d,K,y,evalmat,initgenotype,genotypes):
    

    nu = np.zeros((N+1,d))
    

    nu[0,genotypes.index(initgenotype)] = 1
    
    for n in range(1,N+1):
        for j in range(d):
            nu[n,j] = sum( evalmat[int(y[i])][0][i,j]*nu[n-1,i] for i in range(d) )

    obj = nu[N,0]
    
    return obj
    
def decompdynamic(N,initialgenotype,T_matrices,alphavalue,batchsize,lo_b=None,bestsol = None):
    global linecounter
    evaluatedsolns.clear()
    genotypes =[[0,0,0,0],[0,0,0,1],[0,0,1,0],[0,0,1,1],[0,1,0,0],[0,1,0,1],[0,1,1,0],[0,1,1,1],[1,0,0,0],[1,0,0,1],[1,0,1,0],[1,0,1,1],[1,1,0,0],[1,1,0,1],[1,1,1,0],[1,1,1,1]]
    d = len(genotypes)
    K = len(T_matrices)
    
    S = len(T_matrices[0])
    
    p=np.matrix([0 for i in range(0,d)])
    q=np.matrix([0 for i in range(0,d)])
   
    wildType = [ 0 for i in range(len(initialgenotype)) ]

    p[0,ConvertBase10(initialgenotype)]=1
    q[0,ConvertBase10(wildType)]=1

    noofbatches = int(len(T_matrices[0])/batchsize)
    
    
    n_jobs = min(noofbatches,60)
    
    lb = 0
    
    evalstart = time.time()
    if bestsol != None:
        lb = forwarddp(N,d,K,bestsol,T_matrices0,initialgenotype,genotypes,alphavalue)
        print("lb of old: ",lb)
        bestlbsoln = bestsol
    
    if len(globalcutlist) > 0:
        n_jobs = min(60,len(globalcutlist))
        results = Parallel(n_jobs)(delayed(forwarddp)(N,d,K,sol,T_matrices0,initialgenotype,genotypes,alphavalue) for sol in globalcutlist)
        lbcandidate = max(results)
        if lbcandidate > lb:
            lb = lbcandidate
            bestlbsoln = globalcutlist[results.index(lbcandidate)]
    
    evalend = time.time()
    print("Eval Time: ", np.round(evalend-evalstart,3))
    
    ub = 1
    
    nogoodcutlist = []
    
    tlist = []
    for batchnumber in range(noofbatches):
        tlist.append(tdivider(T_matrices,batchsize,batchnumber))
        
        
    totalstart = time.time()
    
    itercount = 0
    
    scen_dict ={}
    scen_obj = []
    
    
    while ((itercount < 5) and ((ub-lb) > 0.01)):
        
        if itercount >= 1:
            tlist = []
            for i in range(S):
                scen_dict[i] = scen_obj[i]
            scen_dict = dict(sorted(scen_dict.items(), key=lambda x:x[1]))

            orderedkeylist = list(scen_dict.keys())
            
            batchidlist = []
            for i in range(noofbatches):
                batchidlist.append([])
            
            for i in range(S):
                batchidlist[i%noofbatches].append(orderedkeylist[i])
                
            for i in range(noofbatches):
                tlist.append(tassigner(T_matrices,batchidlist[i]))

            scen_obj = []
            

        start = time.time()

        
        results = Parallel(n_jobs)(delayed(timeinvariantlp)(N,d,K,tlist[i],initialgenotype,genotypes,alphavalue,nogoodcutlist) for i in range(noofbatches) )
        
        end = time.time()
        objectives = list()
        solutions = list()
        
        
        for i in range(noofbatches):
            objectives.append(results[i][0])
            solutions.append(results[i][1])
           
            
        calculations = []
        for solution in solutions:
            calculations.append(forwarddp(N,d,K,solution,T_matrices0,initialgenotype,genotypes,alphavalue))
        
        if max(calculations) > lb:
            maxindex = calculations.index(max(calculations))
            bestlbsoln = solutions[maxindex]
            
        lb = max(max(calculations),lb)
        
        ub = min(ub,sum(objectives)/len(objectives))
        
        print("bestsol:",bestlbsoln)
    
        
                        
        print("\nLB: {},\nUB: {}".format(lb,ub))
        
        globalcutlist.extend(solutions)
        
        
        for s in range(len(T_matrices0[0])):
            tmat = []
            for k in range(K):
                tmat.append([T_matrices0[k][s]])
            val = onescendynamicevaluate(N,d,K,bestlbsoln,tmat,initialgenotype,genotypes)
            scen_obj.append(val)
        
        end = time.time()
        timeelapsed = end-start
        print("time elapsed in this iteration: ",timeelapsed)
        
        
        clusterlist.clear()
        itercount += 1
        
        itertime = time.time()
        print(itertime-totalstart)
        
        sys.stdout.flush()

        
    totalend = time.time()
    
    totalelapsed = totalend-totalstart
    
    print("\nSolution that gives the best lb: ",bestlbsoln)
    print("Best objective value: ",lb)
    print("Total time ",totalelapsed)
    print("No. of iterations: ", itercount)
    # cutfile.write(str(np.round(lb,5))+"\t"+str(bestlbsoln))
    
    print("\nOut of sample evaluation:")
    zstaravg = forwarddp(N,d,K,bestlbsoln,T_matrices1,initialgenotype,genotypes,1)
    zworstten = forwarddp(N,d,K,bestlbsoln,T_matrices1,initialgenotype,genotypes,0.1)
    print("\nzstaravg: {}\nzworstten: {}".format(zstaravg, zworstten))
    
    evalfile.write("\n"+str(linecounter)+"\t"+str(N)+"\t"+str(initialgenotype)+"\t"+str(alphavalue)+"\t"+str(np.round(lb,3))+"\t"+str(np.round(zstaravg,3))+"\t"+str(np.round(zworstten,3))+"\t"+str(np.round(lb,3))+"\t"+str(np.round(ub,3))+"\t"+str(itercount)+"\t"+str(np.round(totalelapsed,3))+"\t"+str(bestlbsoln) )
    
    evalfile.flush()
    # globalcutlist.clear()
    linecounter +=1

    print("________________\n")

                
                
sys.stdout = open('soloutput.txt', 'wt')

evalfile = open("eval_file.txt", "wt")

evalfile.write("rowno\tN\tgenotype\talpha\tBestobj\tZavg\tzw10\tlb\tub\tnoiters\ttime")


H = 2000
random.seed(10)
labels0, T_matrices0, instanceType0 = ReadMiraetalMatrix(matrixType="cpm",sampleSize = H,tallflag = True)
# # labels0, T_matrices0, instanceType0 = ReadMiraetalMatrix(matrixType="cpm",sampleSize=1000,tallflag=True)

random.seed(20)
labels0, T_matrices1, instanceType0 = ReadMiraetalMatrix(matrixType="cpm",sampleSize = H,tallflag = True)
# labels1, T_matrices1, instanceType1 = ReadMiraetalMatrix(matrixType="cpm",sampleSize=1000,tallflag=True)



T_matrices = list(T_matrices0)
idlst = []
H = len(T_matrices0[0])
for h in range(H):
    idlst.append(np.matrix(np.identity(16)))
T_matrices.append(idlst)

T_matrices0 = T_matrices

T_matrices = list(T_matrices1)
idlst = []
H = len(T_matrices1[0])
for h in range(H):
    idlst.append(np.matrix(np.identity(16)))
T_matrices.append(idlst)

T_matrices1 = T_matrices


def parse_line(line):
    columns = line.strip().split('\t')
    first_element = float(columns[0])
    second_element = loads(columns[1])
    third_element = loads(columns[2])
    fourth_element = loads(columns[3])
    
    return [first_element, second_element, third_element, fourth_element]

def parse_cutfile(filename):
    data = []
    with open(filename, 'r') as file:
        for line in file:
            data.append(parse_line(line))
    return data



############## main

#for transferring the cuts
# cutfile = open("cutfilename.txt", "wt")
# filename = 'newcuts.txt'
# cut_data = parse_cutfile(filename)



# ingenotypes = [[0,0,0,1],[0,0,1,0],[0,0,1,1],[0,1,0,0],[0,1,0,1],[0,1,1,0],[0,1,1,1],[1,0,0,0],[1,0,0,1],[1,0,1,0],[1,0,1,1],[1,1,0,0],[1,1,0,1],[1,1,1,0],[1,1,1,1]]
ingenotypes = [[0,0,0,1]]

nlist = [3]
alphavals = [0.1]
for N in nlist:
    for gen in ingenotypes:
        if gen != [0,0,0,0]:
            for alpha in alphavals:
                print(N,gen,alpha)
                lb = 0
                bestsoln = None
                # for i in range(len(cut_data)):
                #     if cut_data[i][2] == gen:
                #         lb = cut_data[i][0]
                #         bestsoln = cut_data[i][1]
                #         globalcutlist = cut_data[i][3]
                #         break
                decompdynamic(N,gen,T_matrices0,alpha,50,lo_b=lb,bestsol = bestsoln)
                # cutfile.write("\t"+str(gen)+"\t"+str(globalcutlist)+"\n")
                # cutfile.flush()
                sys.stdout.flush()
                globalcutlist.clear()
                # timeinvariantlp(N,d,K,tmat,initgenotype,genotypes,alpha,ngclist)
############## main
# cutfile.close()
evalfile.close()


# def forwarddpnew(N,d,K,y,evalmat,initgenotype):
    
#     genotypes =[[0,0,0,0],[0,0,0,1],[0,0,1,0],[0,0,1,1],[0,1,0,0],[0,1,0,1],[0,1,1,0],[0,1,1,1],[1,0,0,0],[1,0,0,1],[1,0,1,0],[1,0,1,1],[1,1,0,0],[1,1,0,1],[1,1,1,0],[1,1,1,1]]

    
#     H = len(evalmat[0])

#     nu = np.zeros((H,N+1,d))
    
#     for h in range(H):
#         nu[h,0,genotypes.index(initgenotype)] = 1
#     for h in range(H):
#         for n in range(1,N+1):
#             for j in range(d):
#                 # nu[n,j] = sum( evalmat[int(y[i])][0][i,j]*nu[n-1,i] for i in range(d) )
#                 nu[h,n,j] = sum(evalmat[(y[i])][h][i,j]*nu[h,n-1,i] for i in range(d) )
    
#     obj = []
    
#     for h in range(H):
#         obj.append(nu[h,N,0])
        
        
    
#     alpha = 1
#     heapq.heapify(obj)
#     smallestelts = heapq.nsmallest(int(alpha*H), obj)
#     avg = sum(smallestelts) / len(smallestelts)
#     result = avg
#     print(avg)
    
#     alpha = 0.2
#     heapq.heapify(obj)
#     smallestelts = heapq.nsmallest(int(alpha*H), obj)
#     avg = sum(smallestelts) / len(smallestelts)
#     result = avg
#     print(avg)
    
#     alpha = 0.1
#     heapq.heapify(obj)
#     smallestelts = heapq.nsmallest(int(alpha*H), obj)
#     avg = sum(smallestelts) / len(smallestelts)
#     result = avg
#     print(avg)
    
#     alpha = 0.05
#     heapq.heapify(obj)
#     smallestelts = heapq.nsmallest(int(alpha*H), obj)
#     avg = sum(smallestelts) / len(smallestelts)
#     result = avg
#     print(avg)
    
#     return result
