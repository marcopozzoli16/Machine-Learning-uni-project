#Elaborato Machine Learning - Farina, Pozzoli, Rivolta

#Dataset relativo a problemi al cuore negli USA.
#Il target indica se il paziente ha avuto infarti nell'ultimo anno.
#Le altre variabili forniscono informazioni riguardanti la salute del paziente, oltre ad alcune 
#informazioni anagrafiche e abitudinali.

#I dati provengono da https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data?select=2022
#Sono raccolti mediante sondaggi telefonici, ed è parte del più grande dataset di sondaggi sulla salute al mondo.

data<-read.csv("heart_2022_no_nans.csv", stringsAsFactors = T)
summary(data)

library(caret)

#osserviamo come è distribuito il target:
table(data$HadHeartAttack)/nrow(data) 
#~95% No , ~5% Yes, potremmo aver bisogno di balancing

library(funModeling)
library(dplyr)
library(survival)
library(factorMerger)

#vediamo come sono le nostre variabili
status=df_status(data, print_results = T)
#Non abbiamo valori mancanti.


# Preprocessing -----------------------------------------------------------
#Abbiamo già visto che non abbiamo valori mancanti: non ce ne preoccupiamo.

#Facciamo divisione delle variabili in factors e numeric

isfactor <- sapply(data, function(x) is.factor(x))
factordata <- data[, isfactor]
str(factordata)
numeric <- sapply(data, function(x) is.numeric(x))
numeric <-data[, numeric]
str(numeric)

#Collinearità, creiamo matrice R
R=cor(numeric)
R

correlatedPredictors = findCorrelation(R, cutoff = 0.95, names = TRUE)
correlatedPredictors
correlatedPredictors = findCorrelation(R, cutoff = 0.9, names = TRUE)
correlatedPredictors
#Non abbiamo collinearità elevata per quanto riguarda le numeriche

#Covariate con varianza zero e varianza vicino a zero 
nzv = nearZeroVar(data, saveMetrics = TRUE)
nzv
nzv[nzv$nzv == TRUE,]
#nessuna cov ha varianza nulla, ma 'HadStroke', 'HadKidneyDisease', 'BlindOrVisionDifficulty',
#'DifficultyDressingBathing' , 'HighRiskLastYear' hanno Near Zero Variance.
#osserviamo come sono distribuite. HadStroke è il target. avverrà un bilanciamento
table(data$HadStroke)/nrow(data)
table(data$HadKidneyDisease)/nrow(data)
table(data$BlindOrVisionDifficulty)/nrow(data)
table(data$DifficultyDressingBathing)/nrow(data)
table(data$HighRiskLastYear)/nrow(data)

table(data$HadStroke,data$HadHeartAttack)
table(data$HadKidneyDisease,data$HadHeartAttack)
table(data$BlindOrVisionDifficulty,data$HadHeartAttack)
table(data$DifficultyDressingBathing,data$HadHeartAttack)
table(data$HighRiskLastYear,data$HadHeartAttack)
#Sono tutte variabili binarie, hanno distribuzioni con frequenza 'Yes' 3-4%

#Tolgo le variabili con near zero variance
datanzv = data[ , -c(12,17,21,24,39)]
#verifichiamo che non ci sia più near zero variance
nzv2 = nearZeroVar(datanzv, saveMetrics = TRUE)
nzv2[nzv2$nzv == TRUE,]


#Train/Test split
split <- createDataPartition(y=data$HadHeartAttack, p = 0.9, list = FALSE)
train <- data[split,]
test <- data[-split,]
train2 <- datanzv[split,]
test2 <- datanzv[-split,]


# UnderSampling -----------------------------------------------------------

#I nostri dati sono molto sbilanciati, facciamo undersampling.
table(train$HadHeartAttack)

min <- min(table(train$HadHeartAttack))
min

set.seed(123)
train_no <- train[train$HadHeartAttack == "No", ]
train_yes <- train[train$HadHeartAttack == "Yes", ]
train_no_under <- train_no[sample(nrow(train_no), min), ]

train2_no <- train2[train2$HadHeartAttack == "No", ]
train2_yes <- train2[train2$HadHeartAttack == "Yes", ]
train2_no_under <- train2_no[sample(nrow(train2_no), min), ]

# Uniamo i dati undersamplati
train_balanced <- rbind(train_no_under, train_yes)
train2_balanced <- rbind(train2_no_under, train2_yes)

# Controlliamo il nuovo bilanciamento
table(train_balanced$HadHeartAttack)
table(train2_balanced$HadHeartAttack)

### Step 1 - Lanciamo tanti modelli diversi ####

Control=trainControl(method= "cv", number=10,  classProbs = TRUE, summaryFunction=twoClassSummary, verboseIter = TRUE)

# Regressione Logistica ----------------------------------------------------------

RegLog = train(HadHeartAttack~., data=train2_balanced ,  method = 'glm', trControl = Control,metric="Accuracy")
RegLog
cm_reglog <- confusionMatrix(RegLog)
cm_reglog

#Calcoliamo le sample priors e le new priors
prior_train2_Yes <- nrow(train2[train2$HadHeartAttack == "Yes" , ])/nrow(train2)
prior_train2_Yes
prior_train2_No <- 1 - prior_train2_Yes
prior_train2_No
newprior_train2 = 0.5 #usiamo solo una, hanno entrambe valori uguali

#Creiamo la nuova tabella corretta
post_reglog <- cm_reglog$table
post_reglog[1,1] <- cm_reglog$table[1,1]*prior_train2_No/newprior_train2
post_reglog[2,2] <- cm_reglog$table[2,2]*prior_train2_Yes/newprior_train2
post_reglog[1,2] <- cm_reglog$table[1,2]*prior_train2_Yes/newprior_train2
post_reglog[2,1] <- cm_reglog$table[2,1]*prior_train2_No/newprior_train2

post_reglog

#accuracy
acc_reglog = (post_reglog[1,1]+post_reglog[2,2])/100
acc_reglog
#Sensitivity
sens_reglog = (post_reglog[2,2])/(post_reglog[2,2]+post_reglog[1,2])
sens_reglog
#Specificity
spec_reglog = (post_reglog[1,1])/(post_reglog[1,1]+post_reglog[2,1])
spec_reglog
#F1
f1_reglog = 2*post_reglog[2,2]/(2*post_reglog[2,2]+post_reglog[1,2]+post_reglog[2,1])
f1_reglog


# Train3/4 ----------------------------------------------------------------

#creiamo due nuovi dataset, usando la logistica come model selection
summary(RegLog)
varimp = c("HadHeartAttack","State","Sex","GeneralHealth","MentalHealthDays","LastCheckupTime","PhysicalActivities",
           "SleepHours","RemovedTeeth","HadAngina","HadSkinCancer","HadDiabetes","DifficultyWalking",
           "DifficultyErrands","SmokerStatus","ChestScan","RaceEthnicityCategory","AgeCategory","AlcoholDrinkers",
           "HIVTesting","FluVaxLast12","PneumoVaxEver","TetanusLast10Tdap")

#creiamo ora il dataset per i modelli che richiedono model selection partendo da train2.
data3 = datanzv[ , varimp]
train3 = train2[ ,varimp]
test3 = test2[ ,varimp]

data4 = data3
#Prendiamo le quantitative e le rendiamo numeriche, con livelli 1 e 0
#Partiamo dalle binarie
data4$Sex_dummy<-ifelse(data4$Sex=="Male",0,1)
data4$PhysicalActivities_dummy<-ifelse(data4$PhysicalActivities=="No",0,1)
data4$HadAngina_dummy<-ifelse(data4$HadAngina=="No",0,1)
data4$HadSkinCancer_dummy<-ifelse(data4$HadSkinCancer=="No",0,1)
data4$DifficultyWalking_dummy<-ifelse(data4$DifficultyWalking=="No",0,1)
data4$DifficultyErrands_dummy<-ifelse(data4$DifficultyErrands=="No",0,1)
data4$ChestScan_dummy<-ifelse(data4$ChestScan=="No",0,1)
data4$AlcoholDrinkers_dummy<-ifelse(data4$AlcoholDrinkers=="No",0,1)
data4$HIVTesting_dummy<-ifelse(data4$HIVTesting=="No",0,1)
data4$PneumoVaxEver_dummy<-ifelse(data4$PneumoVaxEver=="No",0,1)
data4$FluVaxLast12_dummy<-ifelse(data4$FluVaxLast12=="No",0,1)

data4$GeneralHealth_Dummy <- recode(data4$GeneralHealth , "Poor" = 1 , "Fair" = 2 , "Good" = 3 , "Very good" = 4, "Excellent" = 5)
data4$LastCheckupTime_dummy <- recode(data4$LastCheckupTime , "Within past year (anytime less than 12 months ago)" = 1  , "Within past 2 years (1 year but less than 2 years ago)" = 2 , "Within past 5 years (2 years but less than 5 years ago)" = 3, "5 or more years ago" = 4)
data4$RemovedTeeth_dummy <- recode(data4$RemovedTeeth , "None of them" = 1 , "1 to 5" = 2 , "6 or more, but not all" = 3 , "All" = 4)
data4$HadDiabetes_dummy <- recode(data4$HadDiabetes , "No" = 1 , "No, pre-diabetes or borderline diabetes" = 2 , "Yes, but only during pregnancy (female)" = 3 , "Yes" = 4)
data4$SmokerStatus_dummy <- recode(data4$SmokerStatus , "Never smoked" = 1 , "Former smoker" = 2 , "Current smoker - now smokes some days" = 3 , "Current smoker - now smokes every day" = 4)
data4$RaceEthnicityCategory_dummy <- recode(data4$RaceEthnicityCategory , "Other race only, Non-Hispanic" = 1 , "White only, Non-Hispanic" = 2 , "Multiracial, Non-Hispanic" = 3 , "Black only, Non-Hispanic" = 4, "Hispanic" = 5)
data4$TetanusLast10Tdap_dummy <- recode(data4$TetanusLast10Tdap , "Yes, received Tdap" = 1 , "Yes, received tetanus shot, but not Tdap" = 2 , "Yes, received tetanus shot but not sure what type" = 3 , "No, did not receive any tetanus shot in the past 10 years" = 4)
data4$GeneralHealth_dummy <- recode(data4$GeneralHealth , "Poor" = 1 , "Fair" = 2 , "Good" = 3 , "Very good" = 4, "Excellent" = 5)

data4$AgeCategory_dummy <- as.numeric(data4$AgeCategory)

#rimuovo state, impossibile renderlo dummy, sarebbe inutile
data4 <- data4 %>% select(-State)
#rimuovo le non dummy
data4 = data4[ , -c(1,2,3,5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22)]

#Ora devo standardizzare tutte le variabili.
data4_scal <- as.data.frame(scale(data4))

data4$HadHeartAttack <- data3$HadHeartAttack
data4_scal$HadHeartAttack <- data3$HadHeartAttack

train4 = data4[split ,]
test4 = data4[-split , ]

train4_scal = data4_scal[split ,]
test4_scal = data4_scal[-split , ]

#Ora facciamo Undersampling

set.seed(123)
train3_no <- train3[train3$HadHeartAttack == "No", ]
train3_yes <- train3[train3$HadHeartAttack == "Yes", ]
train3_no_under <- train3_no[sample(nrow(train3_no), min), ]

train4_no <- train4_scal[train4_scal$HadHeartAttack == "No", ]
train4_yes <- train4_scal[train4_scal$HadHeartAttack == "Yes", ]
train4_no_under <- train4_no[sample(nrow(train4_no), min), ]

# Uniamo i dati undersamplati
train3_balanced <- rbind(train3_no_under, train3_yes)
train4_balanced <- rbind(train4_no_under, train4_yes)

# Controlliamo il nuovo bilanciamento
table(train3_balanced$HadHeartAttack)
table(train4_balanced$HadHeartAttack)


#Decision Tree,CART ---------------------------------------------------------------------

tree <- train(HadHeartAttack ~ ., data = train_balanced, method = "rpart", tuneLength = 10 , trControl = Control)
tree
plot(tree)
tree_vedo <-tree$finalModel
print(tree_vedo)
confusionMatrix(tree)

cm_tree <- confusionMatrix(tree)
cm_tree

#Calcoliamo le sample priors e le new priors
prior_train_Yes <- nrow(train[train$HadHeartAttack == "Yes" , ])/nrow(train)
prior_train_Yes
prior_train_No <- 1 - prior_train_Yes
prior_train_No
newprior_train = 0.5 #usiamo solo una, hanno entrambe valori uguali

#Creiamo la nuova tabella corretta
post_tree <- cm_tree$table
post_tree[1,1] <- cm_tree$table[1,1]*prior_train_No/newprior_train
post_tree[2,2] <- cm_tree$table[2,2]*prior_train_Yes/newprior_train
post_tree[1,2] <- cm_tree$table[1,2]*prior_train_Yes/newprior_train
post_tree[2,1] <- cm_tree$table[2,1]*prior_train_No/newprior_train

post_tree

#accuracy
acc_tree = (post_tree[1,1]+post_tree[2,2])/100
acc_tree
#Sensitivity
sens_tree = (post_tree[2,2])/(post_tree[2,2]+post_tree[1,2])
sens_tree
#Specificity
spec_tree = (post_tree[1,1])/(post_tree[1,1]+post_tree[2,1])
spec_tree
#F1
f1_tree = 2*post_tree[2,2]/(2*post_tree[2,2]+post_tree[1,2]+post_tree[2,1])
f1_tree

# KNN ---------------------------------------------------------------------
grid = expand.grid(k=seq(5,15,2))

knn=train(HadHeartAttack~., data=train4_balanced, method = "knn", trControl = Control, tuneLength=5,  tuneGrid=grid)
knn
plot(knn)
cm_knn <- confusionMatrix(knn)
cm_knn

#Calcoliamo le sample priors e le new priors
prior_train4_Yes <- nrow(train4[train4$HadHeartAttack == "Yes" , ])/nrow(train4)
prior_train4_Yes
prior_train4_No <- 1 - prior_train4_Yes
prior_train4_No
newprior_train4 = 0.5 #usiamo solo una, hanno entrambe valori uguali

#Creiamo la nuova tabella corretta
post_knn <- cm_knn$table
post_knn[1,1] <- cm_knn$table[1,1]*prior_train4_No/newprior_train4
post_knn[2,2] <- cm_knn$table[2,2]*prior_train4_Yes/newprior_train4
post_knn[1,2] <- cm_knn$table[1,2]*prior_train4_Yes/newprior_train4
post_knn[2,1] <- cm_knn$table[2,1]*prior_train4_No/newprior_train4

post_knn

#accuracy
acc_knn = (post_knn[1,1]+post_knn[2,2])/100
acc_knn
#Sensitivity
sens_knn = (post_knn[2,2])/(post_knn[2,2]+post_knn[1,2])
sens_knn
#Specificity
spec_knn = (post_knn[1,1])/(post_knn[1,1]+post_knn[2,1])
spec_knn
#F1
f1_knn = 2*post_knn[2,2]/(2*post_knn[2,2]+post_knn[1,2]+post_knn[2,1])
f1_knn

# PLS ---------------------------------------------------------------------

pls=train(HadHeartAttack~., data=train3_balanced , method = "pls", trControl = Control, tuneLength=5)
pls
plot(pls)
cm_pls = confusionMatrix(pls)
cm_pls

#Calcoliamo le sample priors e le new priors
prior_train3_Yes <- nrow(train3[train3$HadHeartAttack == "Yes" , ])/nrow(train3)
prior_train3_Yes
prior_train3_No <- 1 - prior_train3_Yes
prior_train3_No
newprior_train3 = 0.5 #usiamo solo una, hanno entrambe valori uguali

#Creiamo la nuova tabella corretta
post_pls <- cm_pls$table
post_pls[1,1] <- cm_pls$table[1,1]*prior_train3_No/newprior_train3
post_pls[2,2] <- cm_pls$table[2,2]*prior_train3_Yes/newprior_train3
post_pls[1,2] <- cm_pls$table[1,2]*prior_train3_Yes/newprior_train3
post_pls[2,1] <- cm_pls$table[2,1]*prior_train3_No/newprior_train3

post_pls

#accuracy
acc_pls = (post_pls[1,1]+post_pls[2,2])/100
acc_pls
#Sensitivity
sens_pls = (post_pls[2,2])/(post_pls[2,2]+post_pls[1,2])
sens_pls
#Specificity
spec_pls = (post_pls[1,1])/(post_pls[1,1]+post_pls[2,1])
spec_pls
#F1
f1_pls = 2*post_pls[2,2]/(2*post_pls[2,2]+post_pls[1,2]+post_pls[2,1])
f1_pls

# Naive Bayes -------------------------------------------------------------

nb <- train(HadHeartAttack ~ ., data = train2_balanced, method = "naive_bayes",trControl = Control)
nb
plot(nb)
cm_nb = confusionMatrix(nb)
cm_nb

#Creiamo la nuova tabella corretta
post_nb <- cm_nb$table
post_nb[1,1] <- cm_nb$table[1,1]*prior_train2_No/newprior_train2
post_nb[2,2] <- cm_nb$table[2,2]*prior_train2_Yes/newprior_train2
post_nb[1,2] <- cm_nb$table[1,2]*prior_train2_Yes/newprior_train2
post_nb[2,1] <- cm_nb$table[2,1]*prior_train2_No/newprior_train2

post_nb

#accuracy
acc_nb = (post_nb[1,1]+post_nb[2,2])/100
acc_nb
#Sensitivity
sens_nb = (post_nb[2,2])/(post_nb[2,2]+post_nb[1,2])
sens_nb
#Specificity
spec_nb = (post_nb[1,1])/(post_nb[1,1]+post_nb[2,1])
spec_nb
#F1
f1_nb = 2*post_nb[2,2]/(2*post_nb[2,2]+post_nb[1,2]+post_nb[2,1])
f1_nb

# Random Forest -----------------------------------------------------------
gridrf = expand.grid(.mtry=c(1:5))
rf <- train(HadHeartAttack ~ ., data = train_balanced, method = "rf", tuneGrid = gridrf, trControl = Control,
            metric = "ROC")
rf
plot(rf)
cm_rf = confusionMatrix(rf)
cm_rf

post_rf <- cm_rf$table
post_rf[1,1] <- cm_rf$table[1,1]*prior_train_No/newprior_train
post_rf[2,2] <- cm_rf$table[2,2]*prior_train_Yes/newprior_train
post_rf[1,2] <- cm_rf$table[1,2]*prior_train_Yes/newprior_train
post_rf[2,1] <- cm_rf$table[2,1]*prior_train_No/newprior_train

post_rf

#accuracy
acc_rf = (post_rf[1,1]+post_rf[2,2])/100
acc_rf
#Sensitivity
sens_rf = (post_rf[2,2])/(post_rf[2,2]+post_rf[1,2])
sens_rf
#Specificity
spec_rf = (post_rf[1,1])/(post_rf[1,1]+post_rf[2,1])
spec_rf
#F1
f1_rf = 2*post_rf[2,2]/(2*post_rf[2,2]+post_rf[1,2]+post_rf[2,1])
f1_rf

# Rete Neurale ------------------------------------------------------------

nn <- train(HadHeartAttack ~ ., data = train4_balanced, method = "nnet", trControl = Control, metric = "ROC")
nn
plot(nn)
cm_nn = confusionMatrix(nn)
cm_nn

post_nn <- cm_nn$table
post_nn[1,1] <- cm_nn$table[1,1]*prior_train4_No/newprior_train4
post_nn[2,2] <- cm_nn$table[2,2]*prior_train4_Yes/newprior_train4
post_nn[1,2] <- cm_nn$table[1,2]*prior_train4_Yes/newprior_train4
post_nn[2,1] <- cm_nn$table[2,1]*prior_train4_No/newprior_train4

post_nn

#accuracy
acc_nn = (post_nn[1,1]+post_nn[2,2])/100
acc_nn
#Sensitivity
sens_nn = (post_nn[2,2])/(post_nn[2,2]+post_nn[1,2])
sens_nn
#Specificity
spec_nn = (post_nn[1,1])/(post_nn[1,1]+post_nn[2,1])
spec_nn
#F1
f1_nn = 2*post_nn[2,2]/(2*post_nn[2,2]+post_nn[1,2]+post_nn[2,1])
f1_nn

# Bagging -----------------------------------------------------------------

bagg <- train(HadHeartAttack ~ .,data = train_balanced, method = "treebag",trControl = Control,
              metric = "ROC")
bagg
cm_bag = confusionMatrix(bagg)
cm_bag
post_bag <- cm_bag$table
post_bag[1,1] <- cm_bag$table[1,1]*prior_train_No/newprior_train
post_bag[2,2] <- cm_bag$table[2,2]*prior_train_Yes/newprior_train
post_bag[1,2] <- cm_bag$table[1,2]*prior_train_Yes/newprior_train
post_bag[2,1] <- cm_bag$table[2,1]*prior_train_No/newprior_train

post_bag

#accuracy
acc_bag = (post_bag[1,1]+post_bag[2,2])/100
acc_bag
#Sensitivity
sens_bag = (post_bag[2,2])/(post_bag[2,2]+post_bag[1,2])
sens_bag
#Specificity
spec_bag = (post_bag[1,1])/(post_bag[1,1]+post_bag[2,1])
spec_bag
#F1
f1_bag = 2*post_bag[2,2]/(2*post_bag[2,2]+post_bag[1,2]+post_bag[2,1])
f1_bag

### STEP 2 - Valutazione delle performance classificative dei vari modelli ####

# Confronto dei risultati
results <- resamples(list(GLM = RegLog,
                          TREE = tree,
                          KNN = knn,
                          NB = nb,
                          PLS = pls,
                          RANDOMFOREST = rf,
                          RETENEURALE = nn,
                          BAGGING = bagg
))

# Summary dei risultati
print(summary(results))

# Plot di confronto
bwplot(results)

# Predizioni sul test set
glm_pred <- predict(RegLog, test2)
tree_pred <- predict(tree, test)
knn_pred <- predict(knn,test4_scal)
nb_pred <- predict(nb, test2)
pls_pred <- predict(pls, test3)
rf_pred <- predict(rf, test)
nn_pred <- predict(nn, test4_scal)
bagg_pred <- predict(bagg, test)

# Matrici di confusione
print("GLM Confusion Matrix:")
confusionMatrix(glm_pred, test2$HadHeartAttack)
print("Decision Tree Confusion Matrix:")
confusionMatrix(tree_pred, test$HadHeartAttack)
print("K-Nearest Neighbour Confusion Matrix:")
confusionMatrix(knn_pred, test4_scal$HadHeartAttack)
print("PLS Confusion Matrix:")
confusionMatrix(pls_pred, test3$HadHeartAttack)
print("Naive Bayes Confusion Matrix:")
confusionMatrix(nb_pred, test2$HadHeartAttack)
print("Random Forest Confusion Matrix:")
confusionMatrix(rf_pred, test$HadHeartAttack)
print("Neural Network Confusion Matrix:")
confusionMatrix(nn_pred, test4$HadHeartAttack)
print("Bagging Confusion Matrix:")
confusionMatrix(bagg_pred, test$HadHeartAttack)

# Curve ROC

# Predizioni delle probabilità
glm_prob <- predict(RegLog, test2, type = "prob")
tree_prob <- predict(tree, test, type = "prob")
knn_prob <- predict(knn, test4_scal, type = "prob")
pls_prob <- predict(pls, test3, type = "prob")
nb_prob <- predict(nb, test2, type = "prob")
rf_prob <- predict(rf, test, type = "prob")
nn_prob <- predict(nn, test4, type = "prob")
bagg_prob <- predict(bagg, test, type = "prob")

library(pROC)

# Curve ROC
roc_glm <- roc(test2$HadHeartAttack, glm_prob[,"Yes"])
roc_tree <- roc(test$HadHeartAttack, tree_prob[,"Yes"])
roc_knn <- roc(test4_scal$HadHeartAttack, knn_prob[,"Yes"])
roc_pls <- roc(test3$HadHeartAttack, pls_prob[,"Yes"])
roc_nb <- roc(test2$HadHeartAttack, nb_prob[,"Yes"])
roc_rf <- roc(test$HadHeartAttack, rf_prob[,"Yes"])
roc_nn <- roc(test4$HadHeartAttack, nn_prob[,"Yes"])
roc_bagg <- roc(test$HadHeartAttack, bagg_prob[,"Yes"])

# Plot delle curve ROC
plot(roc_glm, col = "blue", main = "ROC Curves")
lines(roc_tree, col = "red")
lines(roc_knn, col = "green")
lines(roc_pls, col = "purple")
lines(roc_nb, col = "orange")
lines(roc_rf, col = "yellow")
lines(roc_nn, col = "magenta")
lines(roc_bagg, col = "black")
legend("bottomright", 
       legend = c("GLM", "Tree", "KNN", "PLS", "Naive Bayes", "Random Forest", "Neural Network","Bagging"),
       col = c("blue", "red", "green", "purple", "orange", "yellow","magenta", "black"), 
       lwd = 5,cex=0.6)

#Le curve si sovrappongono, difficile dare un giudizio definitivo.
#Possiamo escludere Neural Network, K-NN, Naive Bayes e Albero decisionale

#Dato che il nosteo scopo è prevedere degli heart attacks, diamo più valore alla sensitivity rispetto 
#alla specificity, in quanto preferiamo avere più falsi positivi che falsi negativi. (meglio avere più pazienti
#a stretta osservaione dello stretto necessario)

#Le AUC sono:
library(ggplot2)

# Creiamo un data frame con i valori AUC e i nomi dei modelli
auc_values <- data.frame(
  Model = c("GLM", "Tree", "k-NN", "PLS", "Naive Bayes", "Random Forest", "Neural Network", "Bagging"),
  AUC = c(auc(roc_glm), auc(roc_tree), auc(roc_knn), auc(roc_pls), auc(roc_nb), auc(roc_rf), auc(roc_nn), auc(roc_bagg))
)
ggplot(auc_values, aes(x = reorder(Model, AUC), y = AUC, fill = Model)) +
  geom_bar(stat = "identity", width = 0.6) +  # Creazione delle barre
  coord_flip() +  # Ruota il grafico per leggibilità
  labs(title = "AUC per Modello", x = "Modello", y = "AUC") +  
  theme_minimal() +  # Tema pulito
  theme(legend.position = "none") +  # Rimuove la legenda
  geom_text(aes(label = round(AUC, 3)), hjust = 1.2, color = "white", fontface = "bold")  # Etichette dentro le barre

#Abbiamo AUC molto buone, maggiori di 0.8
#I modelli migliori sono GLM, RF, PLS e bagging.

#studiamo le relative lift curve per decretare il migliore
glmlift <- data.frame(actual = test2$HadHeartAttack, predicted = glm_prob[,"Yes"])
gain_lift(data = glmlift, score = 'predicted', target = 'actual')

rflift <- data.frame(actual = test4_scal$HadHeartAttack, predicted = knn_prob[,"Yes"])
gain_lift(data = rflift, score = 'predicted', target = 'actual')

plslift <- data.frame(actual = test$HadHeartAttack, predicted = rf_prob[,"Yes"])
gain_lift(data = plslift, score = 'predicted', target = 'actual')

bagglift <- data.frame(actual = test4$HadHeartAttack, predicted = nn_prob[,"Yes"])
gain_lift(data = bagglift, score = 'predicted', target = 'actual')

#I modelli migliori sono pls e GLM.
#Scegliamo PLS in quanto ha miglior sensitivity, e si addice di più al nostro scopo


#### STEP 3 - Valutazione performance classificativa del modello scelto ####

#facciamo previsione con le soglie. incorporiamo le probabilità nel test set
head(pls_prob[,"Yes"])
test3$prob = pls_prob[,"Yes"]

prev=ifelse(test3$prob>0.5, "Yes","No")
prev=as.factor(prev)
head(prev)
summary(prev)

confusionMatrix(prev, test3$HadHeartAttack, positive="Yes")

#Studiamo la soglia
y=test3$HadHeartAttack
y=ifelse(y=="Yes",1,0)
predProbT=test3$prob

library(ROCR)
predRoc <- prediction(predProbT,y)

#Curva ROC
roc.perf = performance(predRoc, measure = "tpr", x.measure = "fpr")
plot(roc.perf)
abline(a=0, b= 1)

# altre metriche con soglia che varia
#Accuracy
acc.perf = performance(predRoc, measure = "acc")
#Specificity
spec.perf = performance(predRoc, measure = "spec")
#Sensitivity
sens.perf = performance(predRoc, measure = "sens")
#precision
prec.perf = performance(predRoc, measure = "prec")

extract_perf_data <- function(perf_obj, metric_name) {
  data.frame(
    Threshold = perf_obj@x.values[[1]],
    Value = perf_obj@y.values[[1]],
    Metric = metric_name
  )
}

perf_data <- rbind(
  extract_perf_data(acc.perf, "Accuracy"),
  extract_perf_data(spec.perf, "Specificity"),
  extract_perf_data(sens.perf, "Sensitivity"),
  extract_perf_data(prec.perf, "Precision")
)

ggplot(perf_data, aes(x = Threshold, y = Value, color = Metric)) +
  geom_line(size = 1) +
  labs(title = "Performance Metrics vs. Threshold",
       x = "Threshold", y = "Metric Value") +
  theme_light() +  
  theme(legend.title = element_blank()) + 
  scale_x_continuous(breaks = seq(0, 1, by = 0.1)) +
  scale_y_continuous(breaks = seq(0, 1, by = 0.1))

#Ci interessa una sensitivity alta, perciò sceglieremo una soglia bassa

#Scegliamo 0.45: è un buon compromesso che permette di avere sensitivity elevata e accuracy e 
#specificity alte, ne risente la precision, che è comunque instabile per valori alti della soglia.


### STEP 4 - Score di nuovi casi ####

#Utilizziamo la nuova soglia e l'applichiamo sui dati.
test3$previsione = ifelse(test3$prob>0.45,"Yes","No")
test3$previsione = as.factor(test3$previsione)
#Creiamo un dataset di score
score <- test3[,c("prob","previsione","HadHeartAttack")]
head(score)
summary(score)
#righe sono previsioni, colonne sono valori veri
table(score$previsione,score$HadHeartAttack)
