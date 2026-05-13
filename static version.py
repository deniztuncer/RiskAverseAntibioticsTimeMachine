# -*- coding: utf-8 -*-
"""
Created on Tue Oct 15 13:24:22 2019

@author: burakkocuk
"""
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
# from sklearn_extra.cluster import KMedoids
from sklearn.cluster import KMeans

from json import loads

# globalsolnlist = []
random.seed(10)
linecounter = 1
tol=1.0e-6
clusterlist = []
globalcutlist = []
evaluatedsolns = []
growthratevector = []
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
    
#    print(S,K,D)
    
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

    
    if noise != None:
        
        print(growthrates[0][0])
                
        #adding noise:
        for elt in growthrates:
            for i in range(len(elt)):
                for j in range(len(elt[i])):
                    elt[i][j] += elt[i][j]*0.01*random.uniform(10,20)
                
        # print(growthrates[0][0])
        print(growthrates[0][0])
        
        global growthratevector
        growthratevector = growthrates
            
    S = sampleSize
    K = len(growthrates)
    D = len(labels)
    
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


def TimeMachineMILP(p, q, T_matricesIn, M, indicesIn, lessSteps = False, alphavalue = None,parallelflag = None,ngclist = None, rskcoeff = None, avgcoeff = None):   #p,q: ROW-vectors, T_matrices:set of data matrices, M:number of steps 

    def nogoodcutadder(model,Lambda,N,cutlist):
        for cut in cutlist:
            model.addConstr( quicksum(Lambda[n+1,cut[n]] for n in range(N)) <= N-1)
    
    def AddStochasticVectorConstraint(model, u, Lambda):    #Lambda can either be a binary variable OR 1
        model.addConstr((u.sum(0,'*') == Lambda),name="stochastic_vec_constraint")
    def ExtendedFormulation(model, Lambda, N, T_matrices, p, Uf_vars, bigM): #p is an r times d matrix
   
        r,d=p.shape
       
        K = len(T_matrices)
        H = len(T_matrices[0])
    
    
        model.addConstrs(p[i,j]==Uf_vars[h][0][i,j] for i in range(r) for j in range(d) for h in range(H))
        
        #auxiliary variable vectors
        
        Vf_vars={}
        for h in range(H):
            for n in range(1,N+1):
                for k in range(0,K):
                    Vf_vars[h,n-1,k]=model.addVars(r,d,vtype=GRB.CONTINUOUS, name="v"+str(n-1)+","+str(k))   
                    AddStochasticVectorConstraint(model, Vf_vars[h,n-1,k], Lambda[n,k])
                            
    
        #extended formulation
        model.addConstrs(((quicksum(Vf_vars[h,n-1,k][i,l]*T_matrices[k][h][l,j] for k in range(K) for l in range(d)) == Uf_vars[h][n][i,j])
                     for i in range(r) for j in range(d)
                     for n in range(1,N+1) for h in range(H) ),name = "vn-1*t")
        model.addConstrs(((quicksum(Vf_vars[h,n-1,k][i,j] for k in range(K)) == Uf_vars[h][n-1][i,j])
                     for i in range(r) for j in range(d)
                     for n in range(1,N+1) for h in range(H)),name = "vn-1andun-1")
    
    
    
    
    start = time.time()
    model = Model('TimeMachineMILP')
    model.setParam('MIPGapAbs', 0.001)
    model.setParam('OutputFlag', False)
    model.setParam('PoolSearchMode', 0)
    model.setParam('PoolGapAbs', 0.05)
    model.setParam('TimeLimit',7200)
    
    #initializations
    r,d=p.shape
    
    K = len(T_matricesIn)
    H = len(T_matricesIn[0])
    
    
    T_matrices = list(T_matricesIn)
    
    if lessSteps == True:
        idlst = []
        for h in range(H):
            idlst.append(np.matrix(np.identity(d)))
        T_matrices.append(idlst)
        K=K+1
    
    #binary variables
    Lambda = model.addVars(M+1,K, vtype=GRB.BINARY, name="Lambda")

    #product variable vectors
    Uf_vars=[]
    
    for h in range(H):
        hlist = []
        for m in range(0,M+1):
            hlist.append(model.addVars(r,d, vtype=GRB.CONTINUOUS,name="uvars"))
        Uf_vars.append(hlist)
    
    ExtendedFormulation(model, Lambda, M, T_matrices, p, Uf_vars, 1)
    
    #at least 1 antibiotic is used
    model.addConstrs((Lambda.sum(n,'*') == 1) for n in range(M+1))
    


    for elt in globalcutlist:
        for ngcut in globalcutlist:
            cut = LinExpr()
            for i in range(len(ngcut)):
                for j in range(len(ngcut[i])):
                    cut.add(Lambda[i+1,ngcut[i][j]])
            model.addConstr( cut <= len(ngcut)-1)
            
    for cluster in clusterlist:

        for tobecut in cluster.nogoodcut:
            cut = LinExpr()
            for i in range(len(tobecut)):
                for j in range(len(tobecut[i])):
                    cut.add(Lambda[i+1,tobecut[i][j]])
            model.addConstr(cut <= len(tobecut)-1)
    
    #risk averse objective function
    
    if alphavalue != None and alphavalue < 1:
        mu = model.addVars(H, vtype = GRB.CONTINUOUS, lb = 0, ub = GRB.INFINITY,name="mu_vars")
        duallambda = model.addVar(vtype = GRB.CONTINUOUS, lb = -GRB.INFINITY, ub = GRB.INFINITY, name = "duallambda")
        
        
        model.addConstrs( duallambda - mu[h] <= quicksum(q[0,j]*Uf_vars[h][M][0,j] for j in range(d) ) for h in range(H))
        if rskcoeff != None:
            model.setObjective( rskcoeff*(duallambda - ( 1/(alphavalue*H) ) * quicksum(mu[h] for h in range(H) )) + avgcoeff*(1/H*quicksum(q[0,j]*Uf_vars[h][M][0,j] for j in range(d) for h in range(H))) ,GRB.MAXIMIZE)
        else:
            model.setObjective( duallambda - ( 1/(alphavalue*H) ) * quicksum(mu[h] for h in range(H) ),GRB.MAXIMIZE)
    #objective function
    else:
        model.setObjective((1/H*quicksum(q[0,j]*Uf_vars[h][M][0,j] for j in range(d) for h in range(H))), GRB.MAXIMIZE)


    if True:
        #first step cannot be identity matrix
        model.addConstr(Lambda[1,K-1]==0)
        
        #optional symmetry breaking constraints
        model.addConstrs(Lambda[m,K-1] <= Lambda[m+1,K-1] for m in range(1,M))
        
            

    model.optimize()

    
    optVal = model.ObjBound     
    bbNode = model.NodeCount
    end = time.time()
    timeElapsed = end-start

    
    T_ordered=[]
    T_order = []
    for m in range(1,M+1):

        for k in range(0,K):
            if Lambda[m,k].x > 0.5:
                T_order.append(k)
    T_ordered.append(T_order)

    for elt in range(1,model.SolCount):
        model.setParam('SolutionNumber', elt)
        T_order=[]
        for m in range(1,M+1):
            for k in range(0,K):
                if Lambda[m,k].Xn > 0.5:
                    T_order.append(k)
        T_ordered.append(T_order)
                    
    
    del model
    
    if parallelflag != None:
        return [optVal, T_ordered]
    
    return optVal, timeElapsed, bbNode


    
    
def eval_t_calculator(matrixType,sz_eval,sz_eachT,noise=None):
    
    growthrates = readdata()
    
    labels = [[0,0,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1],[0,0,1,1],[1,1,1,0],[1,1,0,1],[1,0,1,1],[0,1,1,1],[1,1,1,1]]
    
    #adding noise:
    if noise != None:

                
        #adding noise:
        for elt in growthrates:
            for i in range(len(elt)):
                for j in range(len(elt[i])):
                    elt[i][j] += elt[i][j]*0.01*random.uniform(1,5)
        print(growthrates[0][0])
    
    S = sz_eval
    K = len(growthrates)
    D = len(labels)
    
    # eval_T = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthrates,labels,matrixType) for k in range(K))
    eval_T = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthratevector,labels,matrixType) for k in range(K))
    evalT = takeaverage(eval_T,K,D)
    
    S = sz_eachT
    
    # eachT = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthrates,labels,matrixType) for k in range(K))
    eachT = Parallel(K)(delayed(ParallelMatrix)(S,D,k,growthratevector,labels,matrixType) for k in range(K))
   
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
    
    

def distancefinder(list1,list2):
    distance = 0
    
    for i in range(len(list1)):
        if list1[i] != list2[i]:
            distance += 1
    return distance
    
def evaluator(p,q,T_mat,soln):
    
    H = len(T_mat[0])
    M = len(soln)
    
    allevals = list()
    
    for h in range(H):
        u=np.matrix(p)
        for m in range(M):
            u=u*T_mat[soln[m]][h]
        allevals.append((u*np.transpose(q))[0,0])
    
    zstaravg = sum(allevals)/len(allevals)
    zmin = min(allevals)
    
    heapq.heapify(allevals)
    
    worstfive = heapq.nsmallest(int(0.05*H),allevals)
    zwsfive = sum(worstfive)/len(worstfive)
    worstten = heapq.nsmallest(int(0.1*H),allevals)
    zwsten = sum(worstten)/len(worstten)
    
    return zstaravg, zwsten, zwsfive, zmin, allevals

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


def distancematrixcalculator(treatments):
    N = len(treatments)
    
    dist = np.zeros((N,N))
    
    for i in range(N):
        for j in range(N):
            if i < j:
                pairdist = distancefinder(treatments[i],treatments[j])
                dist[i][j] = dist[j][i] = pairdist**2
                
    return dist

def allcombsreturner(plansincluster):
    N = len(plansincluster[0])
    
    elements = list()
    
    for i in range(N):
        differentelements = set()
        for elt in plansincluster:
            differentelements.add(elt[i])
        elements.append(list(differentelements))
    
    allcombinations = [list(item) for item in itertools.product(*elements) if item not in plansincluster]
    
    return elements,allcombinations

class Cluster:
    def __init__(self, solutions):
        self.solutions = solutions
        clusterlist.append(self)
        elements,self.tobeevaluated = allcombsreturner(solutions)
        
        
        N=len(solutions[0])

        Identity = len(T_matrices0)-1
        #start position of all as identities
        n_I = N+1
        # first position identity is present
        n_star = N+1

        for sol in solutions:
            for i in range(len(sol)):
                if sol[i] == Identity:
                    # print("yes",i)
                    if i < n_star:
                        n_star = i+1
                        break

        for i in range(N):
            niflag = True
            for sol in solutions:
                if sol[i] != Identity:
                    niflag = False
                    break
            if niflag:
                n_I = i+1
                break
            
        preventholes = list(range(2,n_star-1))

        if n_star <= N:
            newcuts = []
            if not niflag:
                n_I = N
            for nbar in range(n_star-1,n_I):
                thecut = []
                for n in range(nbar):
                    thecut.append(elements[n])
                    if n+1 in preventholes:
                        if Identity not in thecut[n]:
                            thecut[n].append(Identity)
                # if niflag and nbar != n_I:
                if not niflag and nbar != n_I-1:
                    thecut.append([Identity])
                else:
                    thecut.append(elements[N-1])
                
                newcuts.append(thecut)
            
            self.nogoodcut = newcuts
            
            for cut in newcuts:
                globalcutlist.append(cut)
            
        else:
            self.nogoodcut = elements
            globalcutlist.append(self.nogoodcut)
            


        
def createclusters(labels,treatmentplans):
    
    noofclusters = max(labels)
    clusters = []
    for i in range(noofclusters+1):
        clusteredplans = []
        for j in range(len(labels)):
            if labels[j] == i:
                clusteredplans.append(treatmentplans[j])
        clusters.append(clusteredplans)
    
    for cluster in clusters:
        Cluster(cluster)
    

def scenarioDecompAlgo(M,initialgenotype,T_matrices,instancetype,lessSteps,alphavalue,batchsize,rskcoeff = None, avgcoeff = None,lo_b=None,bestsol = None):
    
    Identity = len(T_matrices)-1
    
    S = len(T_matrices[0])
    noofbatches = int(S/batchsize)
    
    n_jobs = min(noofbatches,60)
    
    if lo_b != None:
        lb = lo_b
    else:
        lb = 0
        
    ub = 1
    
    if bestsol != None:
        bestsol.append(Identity)
        bestlbsoln = bestsol
    
    nogoodcutlist = []
    
    sys.stdout.flush()
    tlist = []
    for batchnumber in range(noofbatches):
        tlist.append(tdivider(T_matrices,batchsize,batchnumber))
        
    d=len(T_matrices[0][0])
    
    p=np.matrix([0 for i in range(0,d)])
    q=np.matrix([0 for i in range(0,d)])
   
    wildType = [ 0 for i in range(len(initialgenotype)) ]

    p[0,ConvertBase10(initialgenotype)]=1
    q[0,ConvertBase10(wildType)]=1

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
            # print(scen_dict)
            orderedkeylist = list(scen_dict.keys())
            
            batchidlist = []
            for i in range(noofbatches):
                batchidlist.append([])
            
            for i in range(S):
                batchidlist[i%noofbatches].append(orderedkeylist[i])
                
            for i in range(noofbatches):
                tlist.append(tassigner(T_matrices,batchidlist[i]))

            scen_obj = []
            
            for i in range(noofbatches):
                print(batchidlist[i])
            
        
        start = time.time()
        results = Parallel(n_jobs)(delayed(TimeMachineMILP)(p,q, tlist[i], M, {}, lessSteps,alphavalue = alphavalue, parallelflag = True, ngclist = nogoodcutlist, rskcoeff = rskcoeff, avgcoeff = avgcoeff) for i in range(noofbatches) )
        
        objectives = list()
        solutions = list()
    

        for i in range(noofbatches):
            objectives.append(results[i][0])
            for j in range(len(results[i][1])):
                if results[i][1][j] not in solutions:
                    solutions.append(results[i][1][j])
        
    
        calculations = []
        for solution in solutions:
            if alphavalue < 1:
                allobjectives = []
            else:
                thesum = 0
            for s in range(len(T_matrices[0])):
                u = np.matrix(p)
                for n in range(M):
                      u=u*T_matrices[solution[n]][s]
                if alphavalue < 1:
                    val = (u*np.transpose(q))[0,0]
                    allobjectives.append(val)
                else:
                    thesum += (u*np.transpose(q))[0,0]
            if alphavalue < 1:
                heapq.heapify(allobjectives)
                smallestvals = heapq.nsmallest(int(alphavalue*len(T_matrices[0])),allobjectives)
                if rskcoeff != None :
                    calculations.append(rskcoeff*sum(smallestvals)/len(smallestvals) + avgcoeff*sum(allobjectives)/len(allobjectives))
                else:
                    calculations.append(sum(smallestvals)/len(smallestvals))
            else:       
                calculations.append(thesum/len(T_matrices[0]))
        
        maxindex = calculations.index(max(calculations))
        
        maxcalc = max(calculations)
        
        if (np.round(maxcalc,5) > lb):
            bestlbsoln = solutions[maxindex]
            lb = maxcalc
        

        for s in range(len(T_matrices[0])):
            u = np.matrix(p)
            for n in range(M):

                u=u*T_matrices[bestlbsoln[n]][s]
            val = (u*np.transpose(q))[0,0]
            scen_obj.append(val)
            
        
        ub = min(sum(objectives)/len(objectives),ub)
        
       
        helper = list()
        for elt in solutions:
            if elt not in helper:
                helper.append(elt)
                
        global clusterlist
        clusterlist = list()
        
        print(globalcutlist)
        
        clusterbegin = time.time()
        
        solutions = helper
        
        distancematrix = distancematrixcalculator(solutions)
        kmeans = KMeans(n_clusters=int(ceil(len(solutions)/2)), random_state=0).fit(distancematrix)
        labels = kmeans.labels_
        
        clusterend = time.time()
        
        createclusters(labels,solutions)
        
        evalbegin = time.time()
        
        print(len(clusterlist))
        print(globalcutlist)  
        
        if len(clusterlist) > 0:
            neweval = []
            for clstr in clusterlist:
                tobeevaluated = clstr.tobeevaluated
                
                for soln in tobeevaluated:
                    ID = tobaseten(soln,13)
                    if ID in evaluatedsolns:
                        pass
                    else:
                        neweval.append(soln)
                        evaluatedsolns.append(ID)
                
            jobcount = min(len(neweval),60)
            
            if len(neweval) > 0:
                calculations = Parallel(jobcount)(delayed(parallelevaluate)(soln,p,alphavalue,T_matrices,M,q) for soln in neweval)
                maxindex = calculations.index(max(calculations))
                if max(calculations) > lb:
                    bestlbsoln = neweval[maxindex]
                    lb = max(max(calculations),lb)
            
        evalend = time.time()
        
        cl = clusterend-clusterbegin
        evl = evalend-evalbegin
        
        print("Clustering,eval time:",np.round(cl,2),np.round(evl,2))
                        
        print("\nLB: {},\nUB: {}".format(lb,ub))
        
        
            
        end = time.time()
        timeelapsed = end-start
        print("time elapsed in this iteration: ",timeelapsed)
        sys.stdout.flush()
        
        clusterlist.clear()
        itercount += 1

        
    totalend = time.time()
    
    timeElapsed = totalend-totalstart
    
    print("\nSolution that gives the best lb: ",bestlbsoln)
    print("Best objective value: ",lb)
    cutfile.write(str(np.round(lb,5))+"\t"+str(bestlbsoln))
    print("Total time ",timeElapsed)
    print("No. of iterations: ",itercount)
    
    print("\nOut of sample evaluation:")
    zstaravg, zworstten, zworstfive, zmin , allz= evaluator(p,q,eval_T_all,bestlbsoln)
    print("\nzstaravg: {}\nzworstten: {}\nzworstfive: {}\nzmin: {}".format(zstaravg, zworstten, zworstfive, zmin))
    
    global linecounter
    evalfile.write("\n"+str(linecounter)+"\t"+str(M)+"\t"+str(initialgenotype)+"\t"+str(alphavalue)+"\t"+str(np.round(lb,3))+"\t"+str(np.round(zstaravg,3))+"\t"+str(np.round(zworstten,3))+"\t"+ str(np.round(lb,3))+"\t"+str(np.round(ub,3))+"\t"+str(itercount)+"\t"+str(np.round(timeElapsed,3))+"\t"+str(bestlbsoln))
    evalfile.flush()
    linecounter +=1
    
    print("________________\n")
    sys.stdout.flush()
    
def bestlbsolntranslator(soln):
    
    # tobereplaced = [1,2,4,6,8,9,13,14,15,18,21,22,23]
    # replacewith = [0,1,2,3,4,5,6,7,8,9,10,11,12]
    
    tobereplaced = [6,8,9,13,14,15,18,21,22,23]
    replacewith = [4,5,6,7,8,9,10,11,12,13]
    translator_dict = dict(map(lambda i,j : (i,j) , tobereplaced,replacewith))
    
    for i in range(len(soln)):
        if soln[i] in tobereplaced:
            soln[i] = translator_dict[soln[i]]
    return soln

def cuttranslator(cutlist):
    
    newcutlist = []
    
    tobereplaced = [6,8,9,13,14,15,18,21,22,23]
    replacewith =  [4,5,6,7, 8, 9, 10,11,12,13]
    
    tobedeleted = [4,5,7,10,11,12,16,17,19,20]
    
    # tobereplaced = [1,2,4,6,8,9,13,14,15,18,21,22,23]
    # replacewith = [0,1,2,3,4,5,6,7,8,9,10,11,12]
    
    # tobedeleted = [0,3,5,7,10,11,12,16,17,19,20]
    
    translator_dict = dict(map(lambda i,j : (i,j) , tobereplaced,replacewith))
    
    for i in range(len(cutlist)):
        newcut = []
        for j in range(len(cutlist[i])):
            sub_newcut = []
            for drug in cutlist[i][j]:
                if drug in tobedeleted:
                    pass
                elif drug in tobereplaced:
                    replacement = translator_dict[drug]
                    sub_newcut.append(replacement)
                else:
                    sub_newcut.append(drug)
            newcut.append(sub_newcut)
        
        addflag = True
        for elt in newcut:
            if len(elt) == 0:
                addflag = False
        if addflag:
            newcutlist.append(newcut)
    return newcutlist
                    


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


sys.stdout = open('soloutput.txt', 'wt')

evalfile = open("eval_file.txt", "wt")
evalfile.write("rowno\tN\tgenotype\talpha\tBestobj\tZavg\tzw10\tlb\tub\tnoiters\ttime")

cutfile = open("cutsfile.txt", "wt")

H=2000

random.seed(10)
labels0, T_matrices0, instanceType0 = ReadMiraetalMatrix(matrixType="cpm",sampleSize = H,tallflag = True,noise=True)

random.seed(20)
eval_T_averaged, eval_T_all = eval_t_calculator(matrixType="cpm",sz_eval = H, sz_eachT = H,noise=True)

idlst = []
for h in range(H):
    idlst.append(np.matrix(np.identity(16)))
T_matrices0.append(idlst)
eval_T_all.append(idlst)


noofsteps =[3]
alphavals =[0.1]
genotypes =[[1,0,0,0]]


for step in noofsteps:
    for gen in genotypes:
        for alpha in alphavals:
            print(step,gen,alpha)
            lb = 0
            bestsoln = None
            # for i in range(len(cut_data)):
            #     if cut_data[i][2] == gen:
            #         lb = cut_data[i][0]
            #         bestsoln = cut_data[i][1]
            #         globalcutlist = cut_data[i][3]
            #         break
                
            # for cut in globalcutlist:
            #     if 13 not in cut[-1]:
            #         cut.append([13])
                    
            # globalcutlist = cuttranslator(globalcutlist)
            # bestsoln = bestlbsolntranslator(bestsoln)
            
            scenarioDecompAlgo(step,gen,T_matrices0,"cpm",lessSteps=False,alphavalue=alpha,batchsize = 50,lo_b = lb,bestsol=bestsoln)

            cutfile.write("\t"+str(gen)+"\t"+str(globalcutlist)+"\n")
            cutfile.flush()
            globalcutlist.clear()
            
cutfile.close()
evalfile.close()