import streamlit as st
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Draw
from rdkit.Chem import rdMolTransforms
# from rdkit.Chem.Draw import MolToImage
import py3Dmol
from rdkit.Chem.rdchem import RWMol

import deepchem as dc
from deepchem.feat import ConvMolFeaturizer
import matplotlib.pyplot as plt


from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
from io import BytesIO






def script1():
    # Create a molecule from SMILES
    smiles = 'CC(=O)NC1=CC=C(C=C1)O'
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    # Generate 3D coordinates
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.UFFOptimizeMolecule(mol)

    # Convert to 3Dmol.js format
    mol_block = Chem.MolToMolBlock(mol)

    # Visualize with py3Dmol
    viewer = py3Dmol.view(width=280, height=180)
    viewer.addModel(mol_block, 'mol')
    viewer.setStyle({'stick': {}})
    viewer.setBackgroundColor('white')
    viewer.zoomTo()
    # viewer.show()
    return viewer

def script2():
    # Define a molecule using SMILES
    smiles = 'CC(=O)NC1=CC=C(C=C1)O'  # Paracetamol
    mol = Chem.MolFromSmiles(smiles)

    # Calculate molecular weight
    mol_weight = Descriptors.MolWt(mol)
    # print(f"Molecular Weight: {mol_weight}")

    # Calculate LogP
    logp = Descriptors.MolLogP(mol)
    # print(f"LogP: {logp}")

    # Calculate Topological Polar Surface Area (TPSA)
    tpsa = Descriptors.TPSA(mol)
    # print(f"Topological Polar Surface Area (TPSA): {tpsa}")

    # Calculate number of hydrogen bond donors
    hbd = Descriptors.NumHDonors(mol)
    # print(f"Number of Hydrogen Bond Donors: {hbd}")

    # Calculate number of hydrogen bond acceptors
    hba = Descriptors.NumHAcceptors(mol)
    # print(f"Number of Hydrogen Bond Acceptors: {hba}")

    # Calculate number of rotatable bonds
    rotatable_bonds = Descriptors.NumRotatableBonds(mol)
    # print(f"Number of Rotatable Bonds: {rotatable_bonds}")

    text = f"""
    **Molecular Properties of {smiles}:**

    - Molecular Weight: {mol_weight:.2f}
    - LogP: {logp:.2f}
    - Topological Polar Surface Area (TPSA): {tpsa:.2f}
    - Number of Hydrogen Bond Donors: {hbd}
    - Number of Hydrogen Bond Acceptors: {hba}
    - Number of Rotatable Bonds: {rotatable_bonds}
    """
    return text

def script3():
    # Original paracetamol molecule
    smiles = 'CC(=O)NC1=CC=C(C=C1)O'
    mol = Chem.MolFromSmiles(smiles)

    # Function to generate variants by modifying substituents
    def generate_variants(mol, num_variants=10):
        variants = []
        for _ in range(num_variants):
            rw_mol = RWMol(mol)
            # Randomly change a hydrogen to a methyl group as an example modification
            idx = rw_mol.GetNumAtoms() - 1  # Last atom index
            rw_mol.ReplaceAtom(idx, Chem.Atom('C'))
            variant = rw_mol.GetMol()
            Chem.SanitizeMol(variant)
            variants.append(variant)
        return variants

    variants = generate_variants(mol)
    variant_smiles = [Chem.MolToSmiles(variant) for variant in variants]
    print("Generated Variants SMILES:", variant_smiles)

    # Calculate molecular descriptors for each variant
    descriptors = []
    for variant in variants:
        desc = [Descriptors.MolWt(variant), Descriptors.NumRotatableBonds(variant)]
        descriptors.append(desc)

    # print("Descriptors for Variants:", descriptors)
    descriptors_text = "\n".join([f"Variant {i+1}: Molecular Weight: {d[0]:.2f}, Rotatable Bonds: {d[1]}" for i, d in enumerate(descriptors)])

    return descriptors_text


def script4():
    # SMILES string for Paracetamol
    variant_smiles = "CC(=O)Nc1ccc(C)cc1"

    # Convert SMILES to molecule
    mol = Chem.MolFromSmiles(variant_smiles)

    # Draw the molecule
    img = Draw.MolToImage(mol, size=(300, 300))
    # plt.imshow(img)
    # plt.axis('off')
    # plt.show()

    buf = BytesIO()
    img.save(buf, format="PNG")
    byte_im = buf.getvalue()

    # Featurize the molecule using DeepChem
    featurizer = ConvMolFeaturizer()
    X_pred = featurizer.featurize([variant_smiles])

    # Check if featurization was successful
    if X_pred is None or len(X_pred) == 0 or X_pred[0] is None:
        # print("Featurization failed for the variant molecule.")
        text = "Featurization failed for the variant molecule."
    else:
        # print("Featurization successful.")
        text = "Featurization successful."
        # print(X_pred)

    return byte_im, text

def script4a():
     # GENERATING VARIANT 1 IMAGE
    

    # Create a molecule from SMILES
    smiles = 'CC(=O)Nc1ccc(C)cc1'
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    # Generate 3D coordinates
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.UFFOptimizeMolecule(mol)

    # Convert to 3Dmol.js format
    mol_block = Chem.MolToMolBlock(mol)

    # Visualize with py3Dmol
    viewer = py3Dmol.view(width=280, height=180)
    viewer.addModel(mol_block, 'mol')
    viewer.setStyle({'stick': {}})
    viewer.setBackgroundColor('white')
    viewer.zoomTo()
    # viewer.show()
    return viewer

def script5():
    # SMILES string for Paracetamol
    smiles = "CC(=O)Nc1ccc(C)cc1"
    molecule = Chem.MolFromSmiles(smiles)

    # Calculate some structural properties
    mol_weight = Descriptors.MolWt(molecule)
    logp = Descriptors.MolLogP(molecule)
    num_h_donors = Descriptors.NumHDonors(molecule)
    num_h_acceptors = Descriptors.NumHAcceptors(molecule)

    # print(f"Molecular Weight: {mol_weight}")
    # print(f"LogP: {logp}")
    # print(f"Number of Hydrogen Donors: {num_h_donors}")
    # print(f"Number of Hydrogen Acceptors: {num_h_acceptors}")

    text = f"""
    **Molecular Properties of {smiles}:**

    - Molecular Weight: {mol_weight:.2f}
    - LogP: {logp:.2f}
    - Number of Hydrogen Bond Donors: {num_h_donors}
    - Number of Hydrogen Bond Acceptors: {num_h_acceptors}
    """


    # Draw the molecule
    img = Draw.MolToImage(molecule, size=(300, 300))

    # Convert image to bytes
    buf = BytesIO()
    img.save(buf, format="PNG")
    byte_im = buf.getvalue()

    return byte_im, text


def script6():
    # dummy dataset for Paracetamol
    data = {
        "Compound": ["Paracetamol_Variant_1", "Paracetamol_Variant_2", "Paracetamol_Variant_3", "Paracetamol_Variant_4"],
        "IC50 (µM)": [1.0, 0.75, 1.25, 0.5],
        "EC50 (µM)": [2.0, 1.5, 2.5, 1.0],
        "Ki (nM)": [15, 10, 20, 5],
        "Cell Viability (%)": [85, 90, 80, 95],
        "Comments": ["Moderate potency", "High potency", "Low potency", "Very high potency"]
    }

    data = pd.DataFrame(data)

    # add SMILES for each variant
    data['smiles'] = ["CC(=O)Nc1ccc(C)cc1"] * len(data)  # Simplified example

    # Saving the DataFrame to a CSV file
    # paracetamol_activity_df.to_csv('paracetamol_activity_data.csv', index=False)

    # Load the synthetic dataset
    # data = pd.DataFrame(data)

    # Function to featurize molecules using RDKit
    def featurize(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        features = np.array([
            Descriptors.MolWt(molecule),
            Descriptors.MolLogP(molecule),
            Descriptors.NumHDonors(molecule),
            Descriptors.NumHAcceptors(molecule)
        ])
        return features
    
    # Featurize
    data['features'] = data['smiles'].apply(featurize)
    data = data.dropna(subset=['features'])

    # Prepare the feature matrix
    X = np.stack(data['features'].values)

    # Extract target values
    y_ic50 = data['IC50 (µM)'].values
    y_ec50 = data['EC50 (µM)'].values
    y_ki = data['Ki (nM)'].values
    y_cv = data['Cell Viability (%)'].values

    # Split the data into training and test sets for each target
    X_train_ic50, X_test_ic50, y_train_ic50, y_test_ic50 = train_test_split(X, y_ic50, test_size=0.2, random_state=42)
    X_train_ec50, X_test_ec50, y_train_ec50, y_test_ec50 = train_test_split(X, y_ec50, test_size=0.2, random_state=42)
    X_train_ki, X_test_ki, y_train_ki, y_test_ki = train_test_split(X, y_ki, test_size=0.2, random_state=42)
    X_train_cv, X_test_cv, y_train_cv, y_test_cv = train_test_split(X, y_cv, test_size=0.2, random_state=42)

    # Train the Random Forest models
    model_ic50 = RandomForestRegressor(n_estimators=100, random_state=42)
    model_ec50 = RandomForestRegressor(n_estimators=100, random_state=42)
    model_ki = RandomForestRegressor(n_estimators=100, random_state=42)
    model_cv = RandomForestRegressor(n_estimators=100, random_state=42)

    model_ic50.fit(X_train_ic50, y_train_ic50)
    model_ec50.fit(X_train_ec50, y_train_ec50)
    model_ki.fit(X_train_ki, y_train_ki)
    model_cv.fit(X_train_cv, y_train_cv)

    # Evaluate the models
    y_pred_ic50 = model_ic50.predict(X_test_ic50)
    y_pred_ec50 = model_ec50.predict(X_test_ec50)
    y_pred_ki = model_ki.predict(X_test_ki)
    y_pred_cv = model_cv.predict(X_test_cv)

    mse_ic50 = mean_squared_error(y_test_ic50, y_pred_ic50)
    mse_ec50 = mean_squared_error(y_test_ec50, y_pred_ec50)
    mse_ki = mean_squared_error(y_test_ki, y_pred_ki)
    mse_cv = mean_squared_error(y_test_cv, y_pred_cv)

    print(f"Mean Squared Error for IC50: {round(mse_ic50,3)}")
    print(f"Mean Squared Error for EC50: {round(mse_ec50,3)}")
    print(f"Mean Squared Error for Ki: {round(mse_ki,3)}")
    print(f"Mean Squared Error for Cell Viability: {round(mse_cv,3)}")

    text = f"""

    - Mean Squared Error for IC50: {mse_ic50}
    - Mean Squared Error for EC50: {mse_ec50}
    - Mean Squared Error for Ki: {mse_ki}
    - Mean Squared Error for Cell Viability: {mse_cv}

    """

    # SMILES string for Paracetamol variant
    target_smiles = "CC(=O)Nc1ccc(C)cc1"

    # Featurize the target molecule
    target_features = featurize(target_smiles)

    # Predict the activities for the target molecule
    if target_features is not None:
        target_features = target_features.reshape(1, -1)  # Reshape to match the model's input

        predicted_ic50 = model_ic50.predict(target_features)
        predicted_ec50 = model_ec50.predict(target_features)
        predicted_ki = model_ki.predict(target_features)
        predicted_cv = model_cv.predict(target_features)

        text2= f"""
        - Predicted IC50 (µM) for Paracetamol: {predicted_ic50[0]}
        - Predicted EC50 (µM) for Paracetamol: {predicted_ec50[0]}
        - Predicted Ki (nM) for Paracetamol: {predicted_ki[0]}
        - Predicted Cell Viability (%) for Paracetamol: {predicted_cv[0]}
        """
        # print(f"Predicted IC50 (µM) for Paracetamol: {predicted_ic50[0]}")
        # print(f"Predicted EC50 (µM) for Paracetamol: {predicted_ec50[0]}")
        # print(f"Predicted Ki (nM) for Paracetamol: {predicted_ki[0]}")
        # print(f"Predicted Cell Viability (%) for Paracetamol: {predicted_cv[0]}")
    else:
        # print("Failed to featurize the target molecule.")
        text2 += f"""
        - Failed to featurize the target molecule.
        """

    
    return text, text2
    
    

def app():
    st.title("Drug Discovery")
    st.selectbox("Generic Name", options=['Paracetamol'] )
    st.selectbox("Available variants", options=['CC(=O)NC1=CC=C(C=C1)O'])
    if st.button('Display'):
        st.write('Display of Molucular Structure')
        view = script1()
        st.plotly_chart(view)
        pass








def app1():
    st.title("Clinical Trial Results")
    st.markdown("Clinical Trials Data Gender and Age wise: ")
    # with cola:
    #     st.image(r"C:\Users\harshithc\Desktop\s2.png")

    # with colb:
    #     st.image(r"C:\Users\harshithc\Desktop\s3.png")

    col1, col2 = st.columns(2)

    with col1:
        st.image(r"C:\Users\harshithc\Desktop\s2.png")

    with col2:
        st.image(r"C:\Users\harshithc\Desktop\s3.png")

    st.text_input("Enter variant to simulate")
    st.button("Predict Outcome")

    st.image(r'C:\Users\harshithc\Downloads\image.png')





    
    



    



if __name__ == "__main__":
    app()
    

